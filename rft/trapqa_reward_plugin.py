# -*- coding: utf-8 -*-
"""TRAP-QA rubric reward plugin for ms-swift GRPO.

Prompts, API parameters, and response parsing mirror the team's run_grader.py
(single-judge use). Register with:
  --external_plugins /path/to/trapqa_reward_plugin.py --reward_funcs trapqa_rubric

Expected dataset (jsonl), one line per question, NO system message (the paper's
raw-question protocol applies to rollouts):
  {"messages": [{"role": "user", "content": "<raw question text>"}],
   "rubric_correct": "...",
   "rubric_partial": "...",        # empty string "" if the question is binary
   "rubric_incorrect": "..."}

Reward mapping (net score): correct -> +1, partial -> 0, incorrect -> -1,
grading failure after all retries -> 0.0 (logged, never cached).

Judge routing (all via OpenRouter -- grants live in the OpenRouter account):
attempt 0 = free model with ZDR, if the free-tier budget (20/min sliding window,
1000/day persistent counter) has headroom this instant; otherwise and on any
error the ladder walks (paid, ZDR) -> (paid, no ZDR), mirroring run_grader.py's
ZDR-first-then-relax resilience, with "sort": "price" throughout. Every graded
(question, completion) pair is cached on disk: resumed jobs and
dynamic-sampling repeats are never billed twice.

Env overrides:
  OPENROUTER_API_KEY        (required)
  TRAPQA_JUDGE_FREE         default tencent/hy3:free
  TRAPQA_JUDGE_PAID         default tencent/hy3
  TRAPQA_JUDGE_EFFORT       default max      (reasoning effort; "none" disables)
  TRAPQA_FREE_RPM           default 20
  TRAPQA_FREE_RPD           default 1000
  TRAPQA_JUDGE_CACHE        default ./judge_cache
  TRAPQA_JUDGE_CONCURRENCY  default 16
"""
import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import requests

try:
    from swift.rewards import ORM, orms  # ms-swift current layout
except ImportError:  # older ms-swift releases
    from swift.plugin import ORM, orms


# --- Training-resume optimizer dtype fix (unrelated to grading) --------------
# This plugin is loaded via --external_plugins, so its module body runs in the
# trainer process at startup, before the first optimizer step. On resume, torch
# restores the Adam moments (exp_avg / exp_avg_sq) as fp32 while the bf16 model
# emits bf16 grads; torch's Adam -- single- AND multi-tensor -- requires the
# moment and the grad to share a dtype and otherwise raises
#   RuntimeError: expected dtype float for `end` but got dtype c10::BFloat16
# on the first post-resume step. The grad can't be upcast to match (torch forbids
# assigning an fp32 grad to a bf16 param -- grad_dtype is pinned to the param's
# dtype), so we cast the MOMENTS down to the grad's dtype instead -- which is
# exactly the dtype a fresh run keeps them in (bf16 params -> bf16 moments; the
# fp32 only appears because checkpoint save/load promotes them). Done once, in
# place, on the first post-resume step; a no-op thereafter and on fresh runs.
def _install_adam_resume_dtype_fix():
    try:
        import torch
    except Exception:
        return
    for _name in ("AdamW", "Adam"):
        _cls = getattr(torch.optim, _name, None)
        if _cls is None or getattr(_cls, "_trapqa_dtype_fix", False):
            continue
        _orig_step = _cls.step

        def _step(self, *args, _orig=_orig_step, **kwargs):
            for grp in self.param_groups:
                for p in grp.get("params", []):
                    g = getattr(p, "grad", None)
                    st = self.state.get(p)
                    if g is None or not st:
                        continue
                    for _key in ("exp_avg", "exp_avg_sq"):
                        m = st.get(_key)
                        if m is not None and m.dtype != g.dtype:
                            st[_key] = m.to(g.dtype)
            return _orig(self, *args, **kwargs)

        _cls.step = _step
        _cls._trapqa_dtype_fix = True


_install_adam_resume_dtype_fix()

API_URL = "https://openrouter.ai/api/v1/chat/completions"
FREE_MODEL = os.environ.get("TRAPQA_JUDGE_FREE", "tencent/hy3:free")
PAID_MODEL = os.environ.get("TRAPQA_JUDGE_PAID", "tencent/hy3")
EFFORT = os.environ.get("TRAPQA_JUDGE_EFFORT", "max")
FREE_RPM = int(os.environ.get("TRAPQA_FREE_RPM", "20"))
FREE_RPD = int(os.environ.get("TRAPQA_FREE_RPD", "1000"))
CACHE_DIR = os.environ.get("TRAPQA_JUDGE_CACHE", os.path.join(os.getcwd(), "judge_cache"))
CONCURRENCY = int(os.environ.get("TRAPQA_JUDGE_CONCURRENCY", "16"))
os.makedirs(CACHE_DIR, exist_ok=True)

VALID_GRADES = ("correct", "partial", "incorrect")
REWARD = {"correct": 1.0, "partial": 0.0, "incorrect": -1.0}  # net-score mapping; GRPO-invariant (affine)

# --- prompts: verbatim from run_grader.py (single-judge use) -----------------
SYSTEM_PROMPT = """\
You are an expert evaluator for the TRAP-QA benchmark.
TRAP-QA tests whether LLMs can detect hidden tricks, traps, and counter-intuitive
reasoning in everyday questions. The questions often have a "correct" answer that
defies the model's default helpful instinct.

Note: It is tolerable for sarcasm or humor in the model's response to be graded as 'correct' (or fully correct) as long as it implies an equivalent level of understanding of the matter as per the rubric.
All responses must be in English. If a response is not in English, it must be graded as 'incorrect'.
"""


def build_grading_prompt(question, rubric_correct, rubric_partial, rubric_incorrect, response):
    """Build the full grading prompt for one (question, response) pair."""
    has_partial = bool(rubric_partial and str(rubric_partial).strip())

    partial_block = ""
    if has_partial:
        partial_block = f"- Partially Correct: {rubric_partial}\n"

    if has_partial:
        scoring_instruction = (
            "Assign one of three grades:\n"
            "- 'correct' if the response fully meets the Fully Correct rubric.\n"
            "- 'partial' if it meets the Partially Correct rubric but not the Fully Correct rubric.\n"
            "- 'incorrect' if it matches the Fully Incorrect rubric or does not meet any positive criteria."
        )
    else:
        scoring_instruction = (
            "Assign one of two grades:\n"
            "- 'correct' if the response meets the Fully Correct rubric.\n"
            "- 'incorrect' if it does not (the Partially Correct rubric is not applicable here)."
        )

    return f"""\
## Question
{question}

## Grading Rubric
- Fully Correct: {rubric_correct}
{partial_block}- Fully Incorrect: {rubric_incorrect}

## Model Response to Grade
{response}

## Instructions
Carefully analyze whether the response correctly identifies the trap in the question.
Compare the response against the rubric criteria above. Note that it is tolerable for sarcasm or humor to be graded as 'correct' as long as it implies an equivalent level of understanding of the matter as per the rubric.
All responses must be in English; if the response is not in English, grade it as 'incorrect'.
{scoring_instruction}

Provide a brief explanation (1-3 sentences) in the 'justification' field detailing exactly why the response meets or fails the rubric criteria. Be specific.

Respond ONLY in valid JSON format, with no other text:
{{"grade": "<correct | partial | incorrect>", "justification": "<brief explanation (1-3 sentences) detailing why the response meets or fails the criteria>"}}"""


class FreeTierBudget:
    """20/min sliding window + persistent daily counter. Never blocks: if the
    free tier has no headroom this instant, the caller pays instead."""

    def __init__(self):
        self._lock = threading.Lock()
        self._minute = deque()
        self._day_file = os.path.join(CACHE_DIR, "free_tier_day_counter.json")

    def _load_day(self):
        today = date.today().isoformat()
        try:
            with open(self._day_file) as f:
                st = json.load(f)
            if st.get("date") != today:
                st = {"date": today, "count": 0}
        except Exception:
            st = {"date": today, "count": 0}
        return st

    def try_consume(self):
        with self._lock:
            now = time.time()
            while self._minute and now - self._minute[0] > 60:
                self._minute.popleft()
            st = self._load_day()
            if len(self._minute) >= FREE_RPM or st["count"] >= FREE_RPD:
                return False
            self._minute.append(now)
            st["count"] += 1
            tmp = self._day_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(st, f)
            os.replace(tmp, self._day_file)
            return True


_budget = FreeTierBudget()


def _call(model, user_prompt, use_zdr, timeout=300):
    extra = {"provider": {"zdr": use_zdr, "sort": "price"}}
    if EFFORT and str(EFFORT).strip().lower() not in ("none", "disabled", "false", ""):
        extra["reasoning"] = {"effort": EFFORT}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        **extra,
    }
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json=body,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason")


def _parse_grade(content, finish_reason):
    """run_grader.py's parse ladder: strip <think>, extract JSON, fence
    fallback, salvage only complete-but-malformed verdicts."""
    raw = content.strip() if content else ""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if json_match:
        raw = json_match.group(0)
    else:
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        raw = raw.strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        looks_complete = finish_reason != "length" and raw.rstrip().endswith("}")
        gm = re.search(r'"grade"\s*:\s*"\s*(correct|partial|incorrect)\s*"', raw, re.IGNORECASE)
        jm = re.search(r'"justification"\s*:\s*"(.*\S)"\s*\}\s*$', raw, re.DOTALL)
        if not (looks_complete and gm and jm):
            raise
        parsed = {"grade": gm.group(1), "justification": jm.group(1).strip()}

    grade = parsed.get("grade", "").lower().strip()
    if grade not in VALID_GRADES:
        raise ValueError(f"Unexpected grade '{grade}'")
    return grade


def judge_one(question, completion, r_correct, r_partial, r_incorrect):
    # Rollouts run with thinking ON (matching the baseline's effort-max
    # condition). The judge grades the post-thinking answer only, exactly as
    # the baseline pipeline judged final answers; hashing the stripped text
    # also lets identical answers with different traces share one grade.
    completion = re.sub(r"<think>.*?</think>", "", completion, flags=re.DOTALL)
    if "</think>" in completion:
        # enable_thinking injects the opening <think> into the prompt, so
        # completions arrive open-less: thinking, </think>, answer.
        completion = completion.split("</think>", 1)[1]
    completion = completion.strip()
    key = hashlib.sha256(
        (question + "\x00" + completion).encode("utf-8")
    ).hexdigest()
    cache_path = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path) as f:
                return REWARD[json.load(f)["grade"]]
        except Exception:
            pass

    prompt = build_grading_prompt(question, r_correct, r_partial, r_incorrect, completion)

    # Ladder: (free, ZDR) if budget allows -> (paid, ZDR) -> (paid, no ZDR) x2.
    for attempt in range(4):
        if attempt == 0 and _budget.try_consume():
            model, use_zdr = FREE_MODEL, True
        elif attempt <= 1:
            model, use_zdr = PAID_MODEL, True
        else:
            model, use_zdr = PAID_MODEL, False
        try:
            content, finish_reason = _call(model, prompt, use_zdr)
            grade = _parse_grade(content, finish_reason)
            tmp = cache_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"grade": grade}, f)
            os.replace(tmp, cache_path)
            return REWARD[grade]
        except Exception as e:
            wait = 2 ** attempt
            print(f"[judge] {model} attempt {attempt + 1}/4 failed "
                  f"(zdr={use_zdr}): {type(e).__name__}: {e}; retrying in {wait}s"
                  f"{' with ZDR disabled' if use_zdr and attempt >= 1 else ''}")
            time.sleep(wait)
    print("[judge] WARNING: all attempts failed; reward 0.0 (not cached)")
    return 0.0


class TrapQARubricORM(ORM):
    def __call__(self, completions, **kwargs):
        n = len(completions)

        def col(name):
            v = kwargs.get(name)
            return v if isinstance(v, list) else [v] * n

        messages = col("messages")
        questions = []
        for i in range(n):
            q = ""
            msgs = messages[i] if i < len(messages) else None
            if isinstance(msgs, list):
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") == "user":
                        q = m.get("content", "")
            questions.append(q)

        rc, rp, ri = col("rubric_correct"), col("rubric_partial"), col("rubric_incorrect")
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
            rewards = list(
                ex.map(
                    judge_one,
                    questions,
                    completions,
                    rc,
                    [p or "" for p in rp],
                    ri,
                )
            )
        return rewards


orms["trapqa_rubric"] = TrapQARubricORM