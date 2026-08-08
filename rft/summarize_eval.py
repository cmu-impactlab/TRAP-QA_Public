#!/usr/bin/env python3
"""Collate the capability-lift eval into one before/after/delta table.

Walks ~/rft/eval/, and for each tier reads base and tuned results and prints
base / tuned / delta per benchmark. EvalScope tiers hold one report file per dataset,
so each dataset (gpqa_diamond, mmlu_pro, commonsense_qa, ...) becomes its own row.

Score extraction:
  * BeyondAIME  -> beyond_aime_result.json ("accuracy")
  * CRUXEval-I  -> cruxeval_i_result.json ("accuracy")
  * core/hle (EvalScope run_task) -> reports/**/*.json, one row per dataset
  * LiveBench   -> livebench_scores.json ("overall")
Any tier whose score can't be located prints "?" with the reason.

Usage:  python summarize_eval.py [EVAL_DIR]        # default: ~/rft/eval
"""
import glob
import json
import os
import re
import sys

EVAL = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/rft/eval")

# tier label (used for the placeholder row if the tier produced nothing)
#   -> (base subdir, tuned subdir, kind)
TIERS = [
    ("core (gpqa_diamond / mmlu_pro / commonsense_qa)", "base", "tuned", "evalscope"),
    ("beyond_aime", "base_beyondaime", "tuned_beyondaime", "beyondaime"),
    ("cruxeval_i", "base_cruxeval_i", "tuned_cruxeval_i", "cruxeval_i"),
    ("hle", "base_judge", "tuned_judge", "evalscope"),
    ("livebench", "base_livebench", "tuned_livebench", "livebench"),
]

SCORE_KEYS = [  # priority order
    "score", "AverageAccuracy", "average_accuracy", "weighted_score",
    "accuracy", "acc", "pass@1", "pass_at_1", "pass_rate", "mean", "avg",
]


def _walk_scores(obj, out, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                for sk in SCORE_KEYS:
                    if k.lower() == sk.lower():
                        out.setdefault(sk, v)
            _walk_scores(v, out, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_scores(v, out, f"{path}[{i}]")


def _pick(found):
    for sk in SCORE_KEYS:
        if sk in found:
            return found[sk]
    return None


def _best_json_score(json_paths):
    found = {}
    for jp in json_paths:
        try:
            _walk_scores(json.load(open(jp)), found)
        except Exception:
            continue
    return _pick(found)


def scores_for(d, kind):
    """Return ({benchmark_name: value}, reason_if_empty)."""
    if not os.path.isdir(d):
        return {}, "dir missing (tier not run?)"

    if kind == "beyondaime":
        jp = os.path.join(d, "beyond_aime_result.json")
        if not os.path.exists(jp):
            return {}, "beyond_aime_result.json missing"
        v = json.load(open(jp)).get("accuracy")
        return ({"beyond_aime": v}, "") if v is not None else ({}, "no 'accuracy' field")

    if kind == "cruxeval_i":
        jp = os.path.join(d, "cruxeval_i_result.json")
        if not os.path.exists(jp):
            return {}, "cruxeval_i_result.json missing"
        obj = json.load(open(jp))
        v = obj.get("accuracy")
        return ({obj.get("dataset", "cruxeval_i"): v}, "") if v is not None else ({}, "no 'accuracy' field")

    if kind == "livebench":
        jp = os.path.join(d, "livebench_scores.json")
        if not os.path.exists(jp):
            return {}, "livebench_scores.json missing"
        obj = json.load(open(jp))
        v = obj.get("overall")
        if v is None:
            return {}, "no judged categories"
        return {"livebench": v}, f"{len(obj.get('per_category', {}))} categories"


    # evalscope: one entry per report JSON, keyed by dataset name
    out = {}
    for jp in glob.glob(os.path.join(d, "**", "reports", "**", "*.json"), recursive=True):
        try:
            obj = json.load(open(jp))
        except Exception:
            continue
        name = obj.get("name") or obj.get("dataset_name") or os.path.splitext(os.path.basename(jp))[0]
        name = str(name).split("@", 1)[-1]   # EvalScope names reports "<served_model>@<dataset>"
        found = {}
        _walk_scores(obj, found)
        v = _pick(found)
        if v is not None:
            out[name] = v
    return (out, "") if out else ({}, "no score in reports/**/*.json")


def fmt(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else "   ?  "


print(f"eval dir: {EVAL}\n")
print(f"{'benchmark':<42}{'base':>9}{'tuned':>9}{'delta':>9}   notes")
print("-" * 92)
for label, b, t, kind in TIERS:
    bs, bn = scores_for(os.path.join(EVAL, b), kind)
    ts, tn = scores_for(os.path.join(EVAL, t), kind)
    names = sorted(set(bs) | set(ts))
    if not names:                       # tier produced nothing -> one placeholder row
        note = "; ".join(x for x in ({bn, tn} - {""}) ) or "no results"
        print(f"{label:<42}{'   ?  ':>9}{'   ?  ':>9}{'   ?  ':>9}   {note}")
        continue
    for name in names:
        bv, tv = bs.get(name), ts.get(name)
        delta = f"{tv - bv:+.3f}" if isinstance(bv, (int, float)) and isinstance(tv, (int, float)) else "   ?  "
        note = "" if (bv is not None and tv is not None) else "base only" if tv is None else "tuned only"
        print(f"{name:<42}{fmt(bv):>9}{fmt(tv):>9}{delta:>9}   {note}")
print("-" * 92)
print("delta = tuned - base (the fine-tune's effect). '?' = score not found for that tier.")