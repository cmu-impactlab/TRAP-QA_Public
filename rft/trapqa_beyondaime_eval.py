# -*- coding: utf-8 -*-
"""BeyondAIME driver -- in-process (no server, no key, no sandbox).

BeyondAIME (ByteDance-Seed/BeyondAIME) is 100 competition-math problems at AIME
#11-15 difficulty and above, manually revised to resist contamination. Every
answer is a positive integer, so grading is exact-match -- no judge, no sandbox.

Runs IN-PROCESS: loads the model with vLLM directly (no deploy server needed --
exact-match has no reason to serve). The MIG/tilelang shims apply via
sitecustomize (TRAPQA_SHIM_PATH). The model's own chat template is used with
thinking enabled, matching the baseline effort-max condition.

vLLM v1 uses `spawn` for its EngineCore workers, which re-import this module; all
executable code therefore lives under `if __name__ == "__main__":` so the workers
don't re-run it (otherwise: "start a new process before bootstrapping" RuntimeError).

Usage (driven by run_trapqa_eval.sh):
  python trapqa_beyondaime_eval.py <model_path> <out_dir> [limit]

Env:
  TRAPQA_EVAL_MAXTOK   default 16384 (max new tokens per problem)
"""
import json
import os
import re
import sys

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPT = ("Solve the following math problem step by step. "
          "The final answer is a single integer; put it within \\boxed{{}}.\n\n{problem}")


def extract_int(text):
    """Final integer answer: strip thinking, take the last \\boxed{}, else the
    last integer. Tolerates thousands separators."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    cand = boxed[-1] if boxed else None
    if cand is None:
        nums = re.findall(r"-?\d[\d,]*", text)
        cand = nums[-1] if nums else None
    if cand is None:
        return None
    m = re.search(r"-?\d+", cand.replace(",", ""))
    return int(m.group()) if m else None


def main():
    model_path = sys.argv[1]
    out_dir = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
    maxtok = int(os.environ.get("TRAPQA_EVAL_MAXTOK", "16384"))

    ds = load_dataset("ByteDance-Seed/BeyondAIME")["test"]
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def render(problem):
        msgs = [{"role": "user", "content": PROMPT.format(problem=problem)}]
        try:  # enable_thinking is Qwen-specific; fall back if the template rejects it
            return tok.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [render(ex["problem"]) for ex in ds]
    llm = LLM(model=model_path, trust_remote_code=True, dtype="bfloat16",
              gpu_memory_utilization=0.9, max_model_len=maxtok + 2048,
              gdn_prefill_backend="triton")   # skip FlashInfer GDN JIT (fails on this node's nvcc)
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=maxtok))

    correct = sum(
        1 for ex, o in zip(ds, outs)
        if (p := extract_int(o.outputs[0].text)) is not None and p == int(ex["answer"])
    )
    n = len(ds)
    acc = correct / n if n else 0.0
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "beyond_aime_result.json"), "w") as f:
        json.dump({"dataset": "beyond_aime", "n": n, "correct": correct, "accuracy": acc}, f, indent=2)
    print(f"[beyond] BeyondAIME accuracy: {acc:.3f} ({correct}/{n}) -> {out_dir}")


if __name__ == "__main__":
    main()