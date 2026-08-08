"""
merge_graded.py - TRAP-QA Graded Checkpoint Merger
==================================================
Merges multiple graded checkpoint JSON progress files (and their results)
from data/evaluated/ directories into one combined progress checkpoint,
re-compiles the consolidated CSV, and runs the analysis report.
"""

import os
import re
import sys
import json
import argparse
import subprocess
import pandas as pd
from datetime import datetime, timezone

# -- add src/ to path so config and run_grader are importable -------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    JUDGE_MODELS, EVALUATED_DIR, GENERATED_DIR, DATASET_FILE,
    COL_ID, USE_DECIDER, DECIDER_MODEL,
)
from run_grader import compile_to_csv, load_responses, load_rubrics, load_checkpoint, save_checkpoint


def safe_filename(name: str) -> str:
    return re.sub(r'[^\w\-.]', '_', name)


def list_graded_runs(evaluated_dir: str) -> list[str]:
    """List all run directories in data/evaluated/ that contain a progress.json."""
    runs = []
    if not os.path.exists(evaluated_dir):
        return []
    for d in os.listdir(evaluated_dir):
        run_path = os.path.join(evaluated_dir, d)
        if not os.path.isdir(run_path):
            continue
        # check if it has a progress.json
        has_progress = any(
            f.endswith("_progress.json")
            for f in os.listdir(run_path)
        )
        if has_progress:
            runs.append(d)
    return sorted(runs)


def select_runs_interactively(runs: list[str]) -> list[str]:
    """Interactive CLI to select multiple runs to merge."""
    print("\n" + "=" * 50)
    print("SELECT GRADED RUNS TO MERGE")
    print("=" * 50)
    for i, r in enumerate(runs, 1):
        print(f"  {i}: {r}")
        
    choice = input("\nEnter numbers of runs to merge (e.g. 1,3), 'all' (or 'q' to quit): ").strip()
    if choice.lower() in ("q", "quit", "exit"):
        print("Exiting merger.")
        sys.exit(0)
        
    if choice.lower() == "all":
        selected = runs
    else:
        indices = []
        for x in choice.split(','):
            x = x.strip()
            if x.isdigit():
                idx = int(x) - 1
                if 0 <= idx < len(runs):
                    indices.append(idx)
        selected = [runs[i] for i in indices]
        
    if not selected:
        print("No valid runs selected. Exiting.")
        sys.exit(1)
        
    return selected


def _entry_completeness(mdata: dict) -> tuple:
    """How authoritative a (question, model) entry is, compared lexically.

    PRESENCE of the current judges/decider comes first: the teammate who actually
    processed a cell has every current judge present -- even one that ERRORED -- plus
    maybe a decider, whereas a stale seed copy from a non-owner never has the new judge
    at all. Non-error quality is only the tie-breaker. This keeps the owner's entry (and
    its error markers, for a later --rerun-errors pass) winning over stale copies even
    when the owner's grading hit an error.
    """
    judges = mdata.get("judges", {})
    present = [j for j in JUDGE_MODELS if isinstance(judges.get(j), dict)]
    n_present = len(present)
    n_ok = sum(1 for j in present if judges[j].get("grade") not in (None, "error"))
    dec = mdata.get("decider")
    dec_present = 1 if isinstance(dec, dict) else 0
    dec_ok = 1 if (dec_present and dec.get("grade") not in (None, "error")) else 0
    return (n_present, dec_present, n_ok, dec_ok)


def merge_checkpoints(paths: list[str], keep_errors: bool = True) -> tuple[dict, set[str]]:
    """Merge completed grades from all checkpoints.

    When the same (question, model) cell appears in several checkpoints -- e.g. each
    teammate seeded from the same base and graded only their range -- the copies held
    by NON-owners are stale for reworded / re-rubriced questions. So rather than blind
    last-writer-wins, the most *complete* source entry (most current judges + a decider,
    i.e. the owner who re-graded the cell) is taken as the base; judges the base lacks
    are then unioned in (so a judge-split across teammates still combines correctly).
    """
    # 1. Collect every source entry per (qid, model), in checkpoint order.
    sources: dict = {}
    original_files = set()
    for path in paths:
        checkpoint = load_checkpoint(path)
        orig_file = checkpoint.get("original_file", "")
        if orig_file:
            original_files.add(orig_file)
        for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
            for model, mdata in model_data.items():
                sources.setdefault(qid_str, {}).setdefault(model, []).append(mdata)

    # 2. Resolve each cell: most-complete entry wins (ties -> later checkpoint).
    master_completed: dict = {}
    for qid_str, models in sources.items():
        master_completed[qid_str] = {}
        for model, entries in models.items():
            base, best = entries[0], _entry_completeness(entries[0])
            for e in entries[1:]:
                c = _entry_completeness(e)
                if c >= best:
                    base, best = e, c

            merged_judges = {
                j: jd for j, jd in base.get("judges", {}).items()
                if keep_errors or jd.get("grade") != "error"
            }
            for e in entries:  # union in judges the base is missing (judge-split safety)
                for j, jd in e.get("judges", {}).items():
                    if j not in merged_judges and (keep_errors or jd.get("grade") != "error"):
                        merged_judges[j] = jd

            result = {"judges": merged_judges}

            dec = base.get("decider")
            if not (isinstance(dec, dict) and (keep_errors or dec.get("grade") != "error")):
                dec = None
                for e in entries:
                    d = e.get("decider")
                    if isinstance(d, dict) and (keep_errors or d.get("grade") != "error"):
                        dec = d
                        break
            if dec is not None:
                result["decider"] = dec

            master_completed[qid_str][model] = result

    return master_completed, original_files


def main():
    parser = argparse.ArgumentParser(description="Merge multiple graded progress checkpoints.")
    parser.add_argument("runs", nargs="*", help="Run directory names in data/evaluated/ to merge")
    parser.add_argument("-o", "--output", help="Name of the merged output run directory")
    parser.add_argument("--dry-run", action="store_true", help="Perform dry-run summary check only")
    parser.add_argument("--discard-errors", dest="keep_errors", action="store_false", default=True,
                        help="Discard 'error' grades during merge (by default, failed runs are kept in the merged results)")
    args = parser.parse_args()

    available_runs = list_graded_runs(EVALUATED_DIR)
    if not available_runs:
        print(f"No graded runs found in {EVALUATED_DIR}/")
        sys.exit(1)

    selected_run_names = args.runs
    if not selected_run_names:
        selected_run_names = select_runs_interactively(available_runs)

    # Resolve paths to progress.json files
    progress_paths = []
    for run_name in selected_run_names:
        run_path = os.path.join(EVALUATED_DIR, run_name)
        if not os.path.isdir(run_path):
            # Try directly as path
            if os.path.exists(run_name) and run_name.endswith(".json"):
                progress_paths.append(run_name)
                continue
            print(f"ERROR: Run directory or file not found: {run_name}")
            sys.exit(1)
            
        progress_files = [f for f in os.listdir(run_path) if f.endswith("_progress.json")]
        if not progress_files:
            print(f"ERROR: No progress.json file found in {run_path}")
            sys.exit(1)
        progress_paths.append(os.path.join(run_path, progress_files[0]))

    print(f"\nMerging {len(progress_paths)} runs:")
    for name in selected_run_names:
        print(f"  - {name}")

    master_completed, original_files = merge_checkpoints(progress_paths, keep_errors=args.keep_errors)
    
    # Summary of questions/models merged
    total_graded_items = sum(len(models) for models in master_completed.values())
    unique_questions = len(master_completed)
    print(f"\nConsolidated: {unique_questions} questions graded ({total_graded_items} model response evaluations in total)")

    output_name = args.output
    if not output_name:
        # Auto-name by the span of merged question IDs, e.g. "merged_1-275". This
        # mirrors run_grader's range naming, so the merged run can be reopened with
        # `--file merged.json --range "<min>-<max>" -r` to fill any ungraded gaps and
        # retry any errors in place -- no -o, no re-merge. (Pass -o to override.)
        qids = sorted(int(q) for q in master_completed.keys())
        output_name = f"merged_{qids[0]}-{qids[-1]}" if qids else "merged"
        print(f"\nAuto-named merged run: {output_name}  (resume range: {qids[0]}-{qids[-1]})" if qids
              else f"\nAuto-named merged run: {output_name}")

    output_name = safe_filename(output_name)
    output_dir = os.path.join(EVALUATED_DIR, output_name)
    
    if args.dry_run:
        print(f"\n[Dry Run] Output directory would be: {output_dir}")
        print("[Dry Run] Done.")
        return

    os.makedirs(output_dir, exist_ok=True)
    merged_progress_path = os.path.join(output_dir, f"graded_{output_name}_progress.json")
    
    # Save combined progress checkpoint
    merged_checkpoint = {
        "last_updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "original_file": list(original_files)[0] if original_files else "",
        "judge_models": JUDGE_MODELS,
        "completed_grades": master_completed
    }
    save_checkpoint(merged_checkpoint, merged_progress_path)
    print(f"\nSaved combined checkpoint JSON: {merged_progress_path}")

    # Load and merge original responses
    responses_dfs = []
    for orig_file in original_files:
        path = os.path.join(GENERATED_DIR, orig_file)
        if os.path.exists(path):
            responses_dfs.append(load_responses(path))
        else:
            print(f"Warning: Original responses file '{orig_file}' not found in {GENERATED_DIR}/")
            
    if not responses_dfs:
        print("ERROR: Could not load any original responses file. Cannot compile CSV.")
        sys.exit(1)
        
    merged_responses_df = pd.concat(responses_dfs, ignore_index=True).drop_duplicates(subset=[COL_ID])
    rubrics = load_rubrics(DATASET_FILE)

    # Compile the merged results into CSV
    compile_to_csv(merged_checkpoint, merged_responses_df, rubrics, output_name)
    


    print("\nMerged run compiled and ready.")


if __name__ == "__main__":
    main()
