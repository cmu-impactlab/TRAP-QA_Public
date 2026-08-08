"""Create the six missing decider-rotation jury-fusion runs.

The individual judgments are fixed evidence.  This script combines the three
non-decider judgments already stored in the completed source runs, then calls
only the selected decider.  It is resumable and refuses to combine mismatched
question/model/response cells.

Usage:
  python src/run_rotated_fusions.py --dry-run
  python src/run_rotated_fusions.py --workers 16
  python src/run_rotated_fusions.py --runs high-cost-gpt,low-cost-qwen
"""

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, os.path.dirname(__file__))
from config import (DATASET_FILE, EVALUATED_DIR, FUSION_RUNS, PANELS,
                    DECIDER_REASONING_EFFORT, atomic_write_text)
from run_grader import build_decider_prompt, grade_response, load_rubrics
from provider_routing import choose_provider_orders

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))
VALID = {"correct", "partial", "incorrect"}

# These are the reference fusion folders plus their standalone decider.
SOURCE_RUNS = {
    "high-cost": ("high-cost-claude", os.path.join("high-cost-single", "claude-alone")),
    "low-cost": ("low-cost-tencent", os.path.join("low-cost-single", "tencent-alone")),
}


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_csv(run):
    # run may be nested (e.g. high-cost-single/claude-alone); the CSV is named after the leaf folder.
    path = os.path.join(EVALUATED_DIR, run, f"graded_{os.path.basename(run)}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing source run: {path}")
    return pd.read_csv(path, keep_default_na=False)


def source_judgments(tier):
    """Return one immutable judge-result map for every (ID, candidate) pair."""
    panel_run, single_run = SOURCE_RUNS[tier]
    panel, single = read_csv(panel_run), read_csv(single_run)
    key_cols = ["ID", "Model", "Response"]
    for df, label in ((panel, panel_run), (single, single_run)):
        if df.duplicated(["ID", "Model"]).any():
            raise ValueError(f"Duplicate question/model cells in {label}")
        if len(df) == 0:
            raise ValueError(f"No cells in {label}")

    expected = set(map(tuple, panel[["ID", "Model"]].itertuples(index=False, name=None)))
    received = set(map(tuple, single[["ID", "Model"]].itertuples(index=False, name=None)))
    if expected != received:
        raise ValueError(f"Source coverage mismatch: {panel_run} vs {single_run}")

    panel_response = panel.set_index(["ID", "Model"])["Response"]
    single_response = single.set_index(["ID", "Model"])["Response"]
    mismatch = [key for key in expected if str(panel_response[key]) != str(single_response[key])]
    if mismatch:
        raise ValueError(f"Response mismatch in {len(mismatch)} source cells; first: {mismatch[0]}")

    results = {}
    for _, row in panel.iterrows():
        key = (int(row["ID"]), row["Model"])
        judges = {}
        for n in range(1, 4):
            model = row[f"Judge{n}_Model"]
            grade = str(row[f"Judge{n}_Grade"]).strip().lower()
            if grade not in VALID:
                raise ValueError(f"Invalid {model} grade at {key}")
            judges[model] = {"grade": grade, "justification": str(row[f"Judge{n}_Justification"])}
        results[key] = {"question": str(row["Question"]), "category": str(row["Category"]),
                        "response": str(row["Response"]), "judges": judges}
    for _, row in single.iterrows():
        key = (int(row["ID"]), row["Model"])
        model, grade = row["Judge1_Model"], str(row["Judge1_Grade"]).strip().lower()
        if grade not in VALID:
            raise ValueError(f"Invalid {model} grade at {key}")
        results[key]["judges"][model] = {"grade": grade, "justification": str(row["Judge1_Justification"])}

    members = set(PANELS[tier]["judges"] + [PANELS[tier]["decider"]])
    for key, item in results.items():
        if set(item["judges"]) != members:
            raise ValueError(f"Expected four independent judges at {key}, found {sorted(item['judges'])}")
    return results


def load_progress(run, judges):
    os.makedirs(os.path.join(EVALUATED_DIR, run), exist_ok=True)
    path = os.path.join(EVALUATED_DIR, run, f"graded_{run}_progress.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            progress = json.load(f)
        if progress.get("judge_models") != judges:
            raise ValueError(f"Existing {run} has different judges; remove or rename it before resuming")
        return progress, path
    return {"last_updated": now_iso(), "original_file": "reused completed individual judgments",
            "judge_models": judges, "completed_grades": {}}, path


def save_progress(progress, path):
    progress["last_updated"] = now_iso()
    atomic_write_text(path, json.dumps(progress, ensure_ascii=False, indent=2))


def complete_decider(entry, decider):
    verdict = entry.get("decider", {})
    return verdict.get("model") == decider and verdict.get("grade") in VALID


def compile_csv(run, progress, source):
    rows = []
    judges = progress["judge_models"]
    for (qid, candidate), item in source.items():
        entry = progress["completed_grades"].get(str(qid), {}).get(candidate, {})
        row = {"ID": qid, "Question": item["question"], "Category": item["category"],
               "Model": candidate, "Response": item["response"]}
        for n, judge in enumerate(judges, 1):
            value = entry.get("judges", {}).get(judge, {})
            row.update({f"Judge{n}_Model": judge, f"Judge{n}_Grade": value.get("grade", ""),
                        f"Judge{n}_Justification": value.get("justification", "")})
        verdict = entry.get("decider", {})
        row.update({"Decider_Model": verdict.get("model", ""), "Decider_Grade": verdict.get("grade", ""),
                    "Decider_Justification": verdict.get("justification", "")})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["ID", "Model"])
    path = os.path.join(EVALUATED_DIR, run, f"graded_{run}.csv")
    df.to_csv(path, index=False)
    return len(df)


def verdict_summary(progress, source, decider):
    valid = errors = 0
    for qid, candidate in source:
        verdict = progress["completed_grades"].get(str(qid), {}).get(candidate, {}).get("decider", {})
        if verdict.get("model") != decider:
            continue
        if verdict.get("grade") in VALID:
            valid += 1
        elif verdict.get("grade") == "error":
            errors += 1
    return valid, errors, len(source) - valid - errors


def run_one(run, source, rubrics, client, workers, dry_run, provider_orders=None):
    spec = FUSION_RUNS[run]
    decider = spec["decider"]
    judges = [model for model in source[next(iter(source))]["judges"] if model != decider]
    progress, progress_path = load_progress(run, judges)
    completed = progress["completed_grades"]
    pending = []
    for key, item in source.items():
        qid, candidate = key
        entry = completed.setdefault(str(qid), {}).setdefault(candidate, {})
        entry["judges"] = {model: item["judges"][model] for model in judges}
        if not complete_decider(entry, decider):
            pending.append(key)
    save_progress(progress, progress_path)
    print(f"{run}: {len(source) - len(pending)}/{len(source)} decider verdicts already complete; {len(pending)} pending")
    if dry_run:
        return len(pending)

    lock = threading.Lock()
    def work(key):
        qid, candidate = key
        item, rubric = source[key], rubrics[qid]
        prompt = build_decider_prompt(rubric["question"], rubric["fully_correct"], rubric["partially_correct"],
                                      rubric["fully_incorrect"], item["response"],
                                      {model: item["judges"][model] for model in judges})
        try:
            verdict = grade_response(client, decider, prompt, reasoning_effort=DECIDER_REASONING_EFFORT,
                                     provider_orders=provider_orders)
            verdict["model"] = decider
        except Exception as exc:
            # Preserve the independent judge inputs and mark just this decider
            # cell for a later resume; one transient provider failure must not
            # discard an otherwise long batch.
            verdict = {"grade": "error", "justification": str(exc), "model": decider}
            print(f"    ⚠️ {run}: Q{qid} / {candidate} failed after retries; saved for automatic resume.")
        with lock:
            completed[str(qid)][candidate]["decider"] = verdict
            save_progress(progress, progress_path)
        return key

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, key) for key in pending]
            for i, future in enumerate(as_completed(futures), 1):
                key = future.result()
                if i % 25 == 0 or i == len(pending):
                    print(f"  {run}: {i}/{len(pending)} completed (latest {key[0]} / {key[1]})")
    rows = compile_csv(run, progress, source)
    print(f"{run}: saved {rows} rows")
    valid, errors, remaining = verdict_summary(progress, source, decider)
    print(f"{run} summary: {valid}/{len(source)} valid | {errors} retryable errors | {remaining} remaining")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Run/resume decider-rotation jury fusions")
    parser.add_argument("--runs", default=None, help="Comma-separated registered fusion runs; default = six missing rotations")
    parser.add_argument("--workers", type=int, default=None,
                        help="Concurrent decider calls; prompts for a value in interactive mode (default 16)")
    parser.add_argument("--dry-run", action="store_true", help="Validate sources and report pending calls only")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be >= 1")
    defaults = [name for name in FUSION_RUNS if name not in ("high-cost-claude", "low-cost-tencent")]
    if args.runs:
        runs = [part.strip() for part in args.runs.split(",") if part.strip()]
    else:
        print("\n" + "=" * 58)
        print("DECIDER-ROTATION JURY FUSION")
        print("=" * 58)
        print("Choose the model that will fuse the other three fixed judges:\n")
        for index, run in enumerate(defaults, 1):
            spec = FUSION_RUNS[run]
            print(f"  {index}. {run:<18} ({spec['tier']} jury; decider: {spec['decider']})")
        print("\n  a. all six missing rotations")
        print("  q. quit")
        while True:
            choice = input("\nChoose number(s), e.g. '1' or '1,3,5' (Enter = all): ").strip().lower()
            if choice in ("q", "quit", "exit"):
                print("No rotation runs selected.")
                return
            if choice in ("", "a", "all"):
                runs = defaults
                break
            try:
                selected = [int(part.strip()) for part in choice.split(",")]
                if not selected or any(n < 1 or n > len(defaults) for n in selected):
                    raise ValueError
                runs = list(dict.fromkeys(defaults[n - 1] for n in selected))
                break
            except ValueError:
                print(f"Please enter numbers 1-{len(defaults)}, separated by commas; 'a' for all; or 'q' to quit.")
        while args.workers is None:
            worker_choice = input("\nConcurrent workers (any positive number, Enter = 16): ").strip()
            if not worker_choice:
                args.workers = 16
                break
            if worker_choice.isdigit() and int(worker_choice) >= 1:
                args.workers = int(worker_choice)
                break
            print("Enter any positive whole number.")
    if args.workers is None:  # non-interactive --runs usage
        args.workers = 16
    unknown = set(runs) - set(FUSION_RUNS)
    if unknown:
        parser.error(f"Unknown run(s): {', '.join(sorted(unknown))}")

    sources = {tier: source_judgments(tier) for tier in {FUSION_RUNS[r]["tier"] for r in runs}}
    rubrics = load_rubrics(DATASET_FILE)
    for tier, source in sources.items():
        missing = {qid for qid, _ in source} - set(rubrics)
        if missing:
            raise ValueError(f"Rubrics missing {len(missing)} {tier} question IDs")
        print(f"Validated {tier} sources: {len(source)} fixed judgment cells")
    if args.dry_run:
        client = None
        provider_orders = {}
    else:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not found in .env")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key,
                        default_headers={"HTTP-Referer": "https://github.com/cmu-impactlab/TRAP-QA_Public",
                                         "X-Title": "TRAP-QA"})
        selected_models = [FUSION_RUNS[run]["decider"] for run in runs]
        provider_orders = choose_provider_orders(selected_models, api_key)
    pending = sum(run_one(run, sources[FUSION_RUNS[run]["tier"]], rubrics, client,
                          args.workers, args.dry_run, provider_orders) for run in runs)
    if args.dry_run:
        print(f"Validation passed. Pending decider calls: {pending}")


if __name__ == "__main__":
    main()
