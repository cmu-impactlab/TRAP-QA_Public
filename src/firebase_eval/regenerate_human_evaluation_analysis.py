"""Regenerate the paper-facing human-validation workbook, report, and figures.

This wrapper keeps the output location explicit and never changes Firebase.
It runs the repository's analysis generator against the selected self-contained
human-evaluation JSON bundle.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from firebase_eval._helpers.schemas import repo_root, resolve_repo_path
else:
    from ._helpers.schemas import repo_root, resolve_repo_path


DEFAULT_BUNDLE = "data/human_evaluation/result.json"
DEFAULT_OUTPUT = "data/validation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default=DEFAULT_BUNDLE, help=f"Human-evaluation JSON bundle (default: {DEFAULT_BUNDLE}).")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, help=f"Report/workbook output directory (default: {DEFAULT_OUTPUT}).")
    parser.add_argument("--dry-run", action="store_true", help="Validate the chosen bundle path without regenerating analysis files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = resolve_repo_path(args.bundle)
    output_dir = resolve_repo_path(args.output_dir)
    if not bundle.is_file():
        raise FileNotFoundError(f"Analysis bundle not found: {bundle}")
    print(f"Input bundle: {bundle}")
    print(f"Output directory: {output_dir}")
    if args.dry_run:
        print("Dry run complete; no analysis files were written.")
        return
    subprocess.run(
        [sys.executable, str(repo_root() / "src" / "validation.py"), "--bundle", str(bundle), "--output-dir", str(output_dir)],
        check=True,
        cwd=repo_root(),
    )


if __name__ == "__main__":
    main()
