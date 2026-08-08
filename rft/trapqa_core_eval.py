# -*- coding: utf-8 -*-
"""Core exact-match tier via EvalScope's run_task (no judge, no sandbox).

Runs against a served endpoint rather than the `swift eval` CLI: that CLI eagerly
enumerates every eval backend at arg-parse time, importing `opencompass` (not
installed) and dying before it evaluates anything. run_task with native datasets
never touches that path -- same as the judge/code drivers here.

gpqa_diamond / mmlu_pro / commonsense_qa are EvalScope-native MCQ datasets; against
a served model, EvalScope scores by parsing the generated answer (no logits), so
the deploy server's thinking template applies server-side.

Usage (driven by run_trapqa_eval.sh):
  python trapqa_core_eval.py <api_url> <served_model_name> <out_dir> <comma_datasets> [limit]
"""
import os
import sys

from evalscope import run_task
from evalscope.config import TaskConfig

api_url = sys.argv[1]
served_model = sys.argv[2]
out_dir = sys.argv[3]
datasets = [d for d in sys.argv[4].split(",") if d]   # native, exact-match, no judge
limit = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None

maxtok = int(os.environ.get("TRAPQA_EVAL_MAXTOK", "16384"))
eval_bs = int(os.environ.get("TRAPQA_EVAL_BS", "48"))

cfg = TaskConfig(
    model=served_model,
    api_url=api_url,
    api_key="EMPTY",
    eval_type="server",
    datasets=datasets,
    generation_config={"max_tokens": maxtok, "temperature": 0},
    eval_batch_size=eval_bs,
    work_dir=out_dir,
    limit=limit,
)

run_task(task_cfg=cfg)