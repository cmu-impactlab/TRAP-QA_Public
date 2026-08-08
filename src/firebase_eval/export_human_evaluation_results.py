"""Build the portable public human-evaluation result JSON.

The input is an immutable, combined internal analysis bundle.  The command
validates the eight completed evaluator rotations, adds all 16 individual and
jury-fusion configurations, and writes one ``.json`` file for
``viewer/human_evaluation_viewer.html``.  It does not contact Firebase.

The output never contains the rubrics.  They stay in ``data/raw/TRAP-QA.xlsx``,
and the viewer reads them from there.

Firebase reading and the study-specific merge are intentionally separate from
this final export step while their historical snapshots are retained.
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


DEFAULT_INPUT = "data/human_evaluation/result.json"
DEFAULT_OUTPUT = "data/human_evaluation/result.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT, help=f"Combined internal bundle (default: {DEFAULT_INPUT}).")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"Portable JSON output (default: {DEFAULT_OUTPUT}).")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the source bundle and evaluator CSVs without writing output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_repo_path(args.input)
    output_path = resolve_repo_path(args.output)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input bundle not found: {input_path}")
    if output_path.suffix.lower() != ".json":
        raise ValueError("--output must end in .json so it can be opened by the public viewer.")
    command = [
        sys.executable,
        str(Path(__file__).parent / "_helpers" / "evaluator_configurations.py"),
        "--input", str(input_path),
        "--output", str(output_path),
    ]
    if args.overwrite:
        command.append("--overwrite")
    if args.dry_run:
        command.append("--dry-run")
    subprocess.run(command, check=True, cwd=repo_root())


if __name__ == "__main__":
    main()
