# -*- coding: utf-8 -*-
"""Judge-graded driver for the capability-lift eval (HLE).

Runs HLE text-only (the multimodal subset is excluded, since a text model would
score the ~14% image items wrong) with no tool access -- the served model answers
from its own weights. Grading is by an hy3 (tencent/hy3) equality judge on
OpenRouter at temperature 0.

HLE produces closed-ended answers graded by an LLM judge for equivalence against
a reference (short exact-match / MCQ). This driver runs it through EvalScope
against an already-served model endpoint (a `swift deploy` vLLM server on
localhost, so the MIG/tilelang shims apply via sitecustomize), with the judge
pointed at hy3 on OpenRouter.

Text-only: HLE's multimodal items are excluded (a text-only 27B would score the
~14% image questions wrong; dropping them keeps accuracy comparable base->tuned).

Usage (driven by run_trapqa_eval.sh):
  python trapqa_judge_eval.py <api_url> <served_model_name> <out_dir> <ds1,ds2> [limit]

Env:
  OPENROUTER_API_KEY      required (the judge calls hy3 on OpenRouter)
  TRAPQA_HLE_JUDGE        default tencent/hy3
  TRAPQA_EVAL_MAXTOK      default 16384
  TRAPQA_EVAL_BS          candidate-request concurrency into vLLM (default 48)
  TRAPQA_JUDGE_WORKERS    parallel judge calls to OpenRouter (default 16)

Field names below follow EvalScope's documented service-eval + LLM-judge API
(judge_model_args / judge_worker_num / eval_batch_size / eval_type).
"""
import os
import sys

from evalscope import run_task
from evalscope.config import TaskConfig

api_url = sys.argv[1]
served_model = sys.argv[2]
out_dir = sys.argv[3]
datasets = [d for d in sys.argv[4].split(",") if d]
limit = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None

key = os.environ.get("OPENROUTER_API_KEY")
if not key:
    sys.exit("FATAL: OPENROUTER_API_KEY not set; the judge datasets need it for hy3.")

judge_model = os.environ.get("TRAPQA_HLE_JUDGE", "tencent/hy3")
maxtok = int(os.environ.get("TRAPQA_EVAL_MAXTOK", "16384"))
eval_bs = int(os.environ.get("TRAPQA_EVAL_BS", "48"))
judge_workers = int(os.environ.get("TRAPQA_JUDGE_WORKERS", "16"))

# Per-dataset args: HLE gets multimodal excluded; others default.
PER_DS = {"hle": {"extra_params": {"include_multi_modal": False}}}
dataset_args = {d: PER_DS.get(d, {}) for d in datasets}

cfg = TaskConfig(
    model=served_model,               # the locally served vLLM endpoint (base or merged)
    api_url=api_url,
    api_key="EMPTY",
    eval_type="server",
    datasets=datasets,
    dataset_args=dataset_args,
    # Judge: hy3 on OpenRouter checks answer-equivalence against the reference.
    judge_strategy="auto",
    judge_model_args={
        "model_id": judge_model,
        "api_url": "https://openrouter.ai/api/v1",
        "api_key": key,
        "generation_config": {"temperature": 0},
    },
    judge_worker_num=judge_workers,   # parallel judge calls (network-bound; safe to raise)
    # Long thinking traces (HLE is 41% math) must not truncate the final answer.
    generation_config={"max_tokens": maxtok, "temperature": 0},
    eval_batch_size=eval_bs,          # candidate concurrency into vLLM (GPU/KV-bound)
    work_dir=out_dir,
    limit=limit,
)

run_task(task_cfg=cfg)