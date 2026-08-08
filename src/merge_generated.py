"""
Merge multiple inference JSON files from data/generated/ into one wide-format file.

Source files are left untouched. Output follows run_inference naming:
  {id_part}_{model_part}_run_{N}.json
"""

import argparse
import json
import os
import re
from typing import List, Optional, Set, Tuple

import pandas as pd

from config import GENERATED_DIR, TOP_MODELS, atomic_write_text
from run_inference import build_filename_parts, next_run_number, sanitize_filename

META_KEYS = {"ID", "Question"}
RUN_PATTERN = re.compile(r"_run_(\d+)\.json$")


def is_valid_response(text) -> bool:
    if text is None:
        return False
    s = str(text).strip()
    if not s:
        return False
    if s.startswith("ERROR:"):
        return False
    return True


def run_number_from_path(path: str) -> int:
    match = RUN_PATTERN.search(os.path.basename(path))
    return int(match.group(1)) if match else 0


def list_result_files(generated_dir: str, include: Optional[List[str]] = None) -> List[str]:
    if include:
        paths = []
        for name in include:
            path = name if os.path.isabs(name) else os.path.join(generated_dir, name)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Not found: {path}")
            paths.append(path)
        return sorted(paths, key=run_number_from_path)

    paths = []
    for name in os.listdir(generated_dir):
        if not name.endswith(".json"):
            continue
        if name.endswith("_progress.json") or name.startswith("."):
            continue
        paths.append(os.path.join(generated_dir, name))
    return sorted(paths, key=run_number_from_path)


def load_dataset_ids() -> list[int]:
    dataset_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "raw",
        "TRAP-QA.xlsx",
    )
    if not os.path.isfile(dataset_path):
        return []
    df = pd.read_excel(dataset_path)
    return sorted(df["ID"].dropna().astype(int).tolist())


def merge_rows(filepaths: List[str]) -> Tuple[dict, Set[str], List[int]]:
    merged: dict[int, dict] = {}
    all_models: set[str] = set()

    for path in filepaths:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)

        for row in rows:
            qid = int(row["ID"])
            all_models.update(k for k in row if k not in META_KEYS)

            if qid not in merged:
                merged[qid] = {"ID": qid, "Question": row["Question"]}

            for key, value in row.items():
                if key in META_KEYS:
                    continue
                existing = merged[qid].get(key)
                if existing is None or not is_valid_response(existing):
                    if value is not None:
                        merged[qid][key] = value
                elif is_valid_response(value):
                    merged[qid][key] = value

    question_ids = sorted(merged.keys())
    return merged, all_models, question_ids


def build_output_name(
    model_slugs: List[str],
    question_ids: List[int],
    valid_ids: List[int],
    generated_dir: str,
) -> str:
    top_slugs = [m["model"] for m in TOP_MODELS]
    selected_models = [{"model": slug} for slug in sorted(model_slugs, key=lambda s: top_slugs.index(s) if s in top_slugs else 999)]

    id_part, model_part = build_filename_parts(selected_models, question_ids, valid_ids or question_ids)
    run_number = next_run_number(generated_dir)
    base = sanitize_filename(f"{id_part}_{model_part}_run_{run_number}")
    return os.path.join(generated_dir, f"{base}.json")


def save_merged(merged: dict[int, dict], output_path: str):
    rows = [merged[qid] for qid in sorted(merged.keys())]
    atomic_write_text(output_path, json.dumps(rows, ensure_ascii=False, indent=2))


def report_invalid_cells(merged: dict, models: List[str]):
    """Flag candidate cells that are ERROR / empty / missing in the merged data,
    so they can be patched (run_inference Mode 2) before grading."""
    cells = []  # (qid, model, reason)
    for qid in sorted(merged.keys()):
        row = merged[qid]
        for model in models:
            if model not in row or row.get(model) is None:
                cells.append((qid, model, "missing"))
                continue
            s = str(row[model]).strip()
            if not s:
                cells.append((qid, model, "empty"))
            elif s.startswith("ERROR:"):
                cells.append((qid, model, "error"))

    if not cells:
        print("\n✅ No ERROR / empty / missing cells among active candidates.")
        return

    by_model: dict = {}
    for qid, model, reason in cells:
        by_model.setdefault(model, []).append((qid, reason))
    n_err     = sum(1 for _, _, r in cells if r == "error")
    n_empty   = sum(1 for _, _, r in cells if r == "empty")
    n_missing = sum(1 for _, _, r in cells if r == "missing")

    print(f"\n⚠️  {len(cells)} invalid candidate cell(s): "
          f"{n_err} ERROR, {n_empty} empty, {n_missing} missing")
    for model in sorted(by_model):
        items = sorted(by_model[model])
        ids = ", ".join(str(qid) for qid, _ in items)
        print(f"  - {model}: {len(items)} (IDs: {ids})")
    print("\n  Patch them in place, then re-merge/re-push:")
    print("    python src/run_inference.py  ->  2 (update existing file)  ->  pick the merged file")
    print("    select the affected IDs + models (gaps refill; type 'overwrite' to redo).")


def print_summary(filepaths: List[str], merged: dict, all_models: Set[str], output_path: str):
    top_slugs = [m["model"] for m in TOP_MODELS]
    present = sorted(all_models, key=lambda s: top_slugs.index(s) if s in top_slugs else 999)
    missing = [s for s in top_slugs if s not in all_models]

    print(f"\nMerged {len(filepaths)} file(s):")
    for path in filepaths:
        print(f"  - {os.path.basename(path)}")

    print(f"\nQuestions: {len(merged)}")
    print(f"Models ({len(present)}):")
    for slug in present:
        filled = sum(1 for row in merged.values() if is_valid_response(row.get(slug)))
        print(f"  - {slug}: {filled}/{len(merged)} valid")

    # Keep-all-but-warn: surface any merged columns that are NOT current
    # candidates (i.e. models removed from TOP_MODELS in a later config revision).
    # They are retained in the output, but flagged so nothing slips in silently.
    stale = [s for s in present if s not in top_slugs]
    if stale:
        print(f"\n⚠️  WARNING: kept {len(stale)} model(s) NOT in current TOP_MODELS config:")
        for slug in stale:
            filled = sum(1 for row in merged.values() if is_valid_response(row.get(slug)))
            print(f"  - {slug}: {filled}/{len(merged)} valid  (retained, not an active candidate)")
        print("  These columns are kept in the merged file. To drop one, clear it with")
        print("  src/clear_role.py --role candidate --model <slug> before/after merging.")

    if missing:
        print(f"\nMissing from TOP_MODELS ({len(missing)}):")
        for slug in missing:
            print(f"  - {slug}")

    # Flag any ERROR / empty / missing cells among the active candidates so they
    # can be patched before grading.
    report_invalid_cells(merged, [s for s in top_slugs if s in all_models])

    print(f"\nOutput: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Merge generated inference JSON files.")
    parser.add_argument(
        "files",
        nargs="*",
        help="Specific filenames in data/generated/ (default: merge all result JSONs)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output path (default: auto-named {id_part}_{model_part}_run_{N}.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary without writing output",
    )
    args = parser.parse_args()

    os.makedirs(GENERATED_DIR, exist_ok=True)
    filepaths = list_result_files(GENERATED_DIR, args.files or None)
    if not filepaths:
        print(f"No result JSON files found in {GENERATED_DIR}/")
        return

    merged, all_models, question_ids = merge_rows(filepaths)
    valid_ids = load_dataset_ids()

    output_path = args.output
    if not output_path:
        output_path = build_output_name(sorted(all_models), question_ids, valid_ids, GENERATED_DIR)

    print_summary(filepaths, merged, all_models, output_path)

    if args.dry_run:
        print("\nDry run — no file written.")
        return

    save_merged(merged, output_path)
    print("\nDone.")


if __name__ == "__main__":
    main()
