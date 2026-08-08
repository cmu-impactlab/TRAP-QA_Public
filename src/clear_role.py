"""
clear_role.py - Role-based deletion of stored responses / grades.
=================================================================
Because the same model can occupy several ROLES at once (e.g. gpt-5.5 is a
candidate, a judge, AND the decider), you can't safely "delete a model" by name.
This tool clears data by ROLE instead, so you can swap a model out of one role
without touching its data in another:

  - candidate : a model's generated answers in a data/generated/*.json file
                (e.g. when swapping one candidate out for another)
  - judge     : a specific judge's grades in a data/evaluated checkpoint
                (cascade-clears that entry's decider)
  - decider   : every decider verdict in a checkpoint (role-keyed, no model arg)

After clearing, re-run the relevant stage to refill:
  - candidate -> python src/run_inference.py  (Mode 2, in-place, fills the gaps)
  - judge / decider -> python src/run_grader.py  (regrades the cleared entries)

Usage:
  python src/clear_role.py --role candidate --model <model-slug>   # pick file interactively
  python src/clear_role.py --role candidate --model <model-slug> --file <results>.json
  python src/clear_role.py --role judge --model <model-slug> --range 1-50
  python src/clear_role.py --role decider --file data/evaluated/<run>/graded_<run>_progress.json
  python src/clear_role.py            # fully interactive (prompts for role/file/model)

Source models can be named by exact slug or any unambiguous substring. Pass
--yes/-y to skip the confirmation prompt.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import GENERATED_DIR, EVALUATED_DIR
from run_inference import (
    select_generated_file,
    load_existing_results,
    save_results_inplace,
    is_valid_response,
    parse_ranges,
)
from run_grader import load_checkpoint, save_checkpoint

META_KEYS = {"ID", "Question"}


# -- Discovery helpers ---------------------------------------------------------

def candidate_models_in(results: dict) -> set:
    """Every candidate-model column present across the generated rows."""
    models = set()
    for row in results.values():
        models.update(k for k in row if k not in META_KEYS)
    return models


def judge_models_in(checkpoint: dict) -> set:
    """Every judge slug present anywhere in the checkpoint (current or deprecated)."""
    models = set()
    for model_data in checkpoint.get("completed_grades", {}).values():
        for mdata in model_data.values():
            models.update(mdata.get("judges", {}).keys())
    return models


def list_checkpoints(evaluated_dir: str):
    """Return [(run_name, progress_path)] for every run dir holding a checkpoint."""
    runs = []
    if not os.path.isdir(evaluated_dir):
        return runs
    for name in sorted(os.listdir(evaluated_dir)):
        sub = os.path.join(evaluated_dir, name)
        if not os.path.isdir(sub):
            continue
        progs = sorted(f for f in os.listdir(sub) if f.endswith("_progress.json"))
        if progs:
            runs.append((name, os.path.join(sub, progs[0])))
    return runs


def select_checkpoint(evaluated_dir: str):
    """Interactive picker for a graded checkpoint. Returns a path or None."""
    runs = list_checkpoints(evaluated_dir)
    if not runs:
        print(f"No graded checkpoints found under {evaluated_dir}.")
        return None
    runs.sort(key=lambda r: os.path.getmtime(r[1]), reverse=True)
    print("\n" + "=" * 50)
    print("SELECT GRADED CHECKPOINT")
    print("=" * 50)
    for i, (name, _) in enumerate(runs, 1):
        tag = "  (most recent)" if i == 1 else ""
        print(f"{i}: {name}{tag}")
    choice = input("\nEnter number (Enter for most recent, 'q' to cancel): ").strip().lower()
    if choice in ("q", "quit", "exit"):
        return None
    if choice == "":
        return runs[0][1]
    if choice.isdigit() and 1 <= int(choice) <= len(runs):
        return runs[int(choice) - 1][1]
    print("Invalid selection.")
    return None


def resolve_model(requested: str, available: set, role: str):
    """Resolve a model by exact slug or unambiguous substring; else prompt to pick."""
    available = sorted(available)
    if not available:
        print(f"No {role} models found to clear.")
        return None

    if requested:
        if requested in available:
            return requested
        matches = [m for m in available if requested.lower() in m.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"Ambiguous {role} '{requested}' matches: {matches}")
            return None
        print(f"No {role} matches '{requested}'. Available: {available}")
        return None

    print(f"\nAvailable {role} model(s):")
    for i, m in enumerate(available, 1):
        print(f"  {i}: {m}")
    choice = input(f"\nSelect {role} to clear (number or name substring): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(available):
        return available[int(choice) - 1]
    matches = [m for m in available if choice.lower() in m.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(f"Ambiguous: {matches}")
        return None
    print(f"No model matches '{choice}'.")
    return None


def resolve_ids(range_str, available_ids):
    """Return a set of selected IDs, or None for 'all'."""
    if not range_str or range_str.strip().lower() == "all":
        return None
    return set(parse_ranges(range_str, list(available_ids)))


def confirm(skip: bool) -> bool:
    if skip:
        return True
    return input("Proceed? (y/n, press Enter for n): ").strip().lower() in ("y", "yes")


# -- Clear operations ----------------------------------------------------------

def clear_candidate(results, order, path, model, id_filter):
    cleared = 0
    for qid, row in results.items():
        if id_filter is not None and qid not in id_filter:
            continue
        if model in row:
            del row[model]
            cleared += 1
    if cleared:
        save_results_inplace(results, path, order)
    return cleared


def clear_judge(checkpoint, model, id_filter):
    cleared = 0
    for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
        if id_filter is not None and int(qid_str) not in id_filter:
            continue
        for mdata in model_data.values():
            judges = mdata.get("judges", {})
            if model in judges:
                del judges[model]
                cleared += 1
                # The decider derives from the judges, so it is now stale ->
                # drop it so the grader regenerates it.
                mdata.pop("decider", None)
    return cleared


def clear_decider(checkpoint, id_filter):
    cleared = 0
    for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
        if id_filter is not None and int(qid_str) not in id_filter:
            continue
        for mdata in model_data.values():
            if "decider" in mdata:
                del mdata["decider"]
                cleared += 1
    return cleared


def count_role(checkpoint, role, model, id_filter):
    count = 0
    for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
        if id_filter is not None and int(qid_str) not in id_filter:
            continue
        for mdata in model_data.values():
            if role == "judge" and model in mdata.get("judges", {}):
                count += 1
            elif role == "decider" and "decider" in mdata:
                count += 1
    return count


# -- Main ----------------------------------------------------------------------

def run_candidate(args):
    path = args.file or select_generated_file(GENERATED_DIR)
    if not path or not os.path.isfile(path):
        print("No valid generated file selected. Exiting.")
        return
    results, order = load_existing_results(path)
    model = resolve_model(args.model, candidate_models_in(results), "candidate")
    if not model:
        return
    id_filter = resolve_ids(args.range, sorted(results.keys()))
    targets = sum(
        1 for qid, row in results.items()
        if (id_filter is None or qid in id_filter) and model in row
    )
    scope = "all questions" if id_filter is None else f"{len(id_filter)} selected question(s)"
    print(f"\nAbout to clear candidate '{model}' from {targets} response(s) "
          f"in {os.path.basename(path)} ({scope}).")
    if not confirm(args.yes):
        print("Cancelled.")
        return
    n = clear_candidate(results, order, path, model, id_filter)
    print(f"Cleared {n} candidate response(s).")
    print("Re-run inference (Mode 2: update existing file in place) to refill the gaps.")


def run_grading_role(args):
    path = args.file or select_checkpoint(EVALUATED_DIR)
    if not path or not os.path.isfile(path):
        print("No valid checkpoint selected. Exiting.")
        return
    checkpoint = load_checkpoint(path)
    available_ids = sorted(int(q) for q in checkpoint.get("completed_grades", {}).keys())
    id_filter = resolve_ids(args.range, available_ids)
    scope = "all questions" if id_filter is None else f"{len(id_filter)} selected question(s)"

    if args.role == "judge":
        model = resolve_model(args.model, judge_models_in(checkpoint), "judge")
        if not model:
            return
        count = count_role(checkpoint, "judge", model, id_filter)
        print(f"\nAbout to clear judge '{model}' from {count} entry(ies) in "
              f"{os.path.basename(path)} ({scope}),")
        print("and cascade-clear those entries' decider.")
        if not confirm(args.yes):
            print("Cancelled.")
            return
        n = clear_judge(checkpoint, model, id_filter)
        save_checkpoint(checkpoint, path)
        print(f"Cleared {n} judge evaluation(s). Re-run the grader to regrade them.")
    else:  # decider
        count = count_role(checkpoint, "decider", None, id_filter)
        print(f"\nAbout to clear ALL decider verdict(s) from {count} entry(ies) in "
              f"{os.path.basename(path)} ({scope}).")
        if not confirm(args.yes):
            print("Cancelled.")
            return
        n = clear_decider(checkpoint, id_filter)
        save_checkpoint(checkpoint, path)
        print(f"Cleared {n} decider verdict(s). Re-run the grader to regenerate them.")


def main():
    parser = argparse.ArgumentParser(
        description="Clear stored responses/grades by ROLE (candidate / judge / decider), "
                    "independent of model names."
    )
    parser.add_argument("--role", choices=["candidate", "judge", "decider"],
                        help="Which role's data to clear")
    parser.add_argument("--model",
                        help="Model slug or substring to clear (candidate/judge). Ignored for decider.")
    parser.add_argument("--file",
                        help="Target file: a data/generated/*.json (candidate) or a "
                             "graded_*_progress.json checkpoint (judge/decider).")
    parser.add_argument("--range",
                        help="Limit to question IDs, e.g. '1, 3-54, 73-78' (default: all)")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="Skip the confirmation prompt")
    args = parser.parse_args()

    role = args.role
    if not role:
        print("Which role's responses do you want to clear?")
        print("  1: candidate  (a model's generated answers in data/generated/)")
        print("  2: judge      (a judge's grades in a data/evaluated checkpoint)")
        print("  3: decider    (all decider verdicts in a checkpoint)")
        role = {"1": "candidate", "2": "judge", "3": "decider"}.get(input("Select [1/2/3]: ").strip())
        if not role:
            print("Invalid role. Exiting.")
            return
        args.role = role

    if role == "candidate":
        run_candidate(args)
    else:
        run_grading_role(args)


if __name__ == "__main__":
    main()
