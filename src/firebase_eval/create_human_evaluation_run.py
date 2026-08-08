"""Create one immutable Firebase human-evaluation run.

This is the supported entry point for creating a new run.  It deliberately
keeps dry runs local: they validate the dataset, response source, and sampling
arguments without initialising Firebase or creating participant codes.

Use a new ``--project-name`` for every real run. A real run verifies the
configured Firebase project before it invokes the internal run-creation
implementation.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from firebase_eval._helpers.firebase_client import initialize_firestore
    from firebase_eval._helpers.response_sources import load_generated_response_rows, load_graded_response_rows
    from firebase_eval._helpers.schemas import repo_root, resolve_repo_path
    from firebase_eval._helpers.run_creation import load_questions, response_docs, validate_evaluated_source_questions
else:
    from ._helpers.firebase_client import initialize_firestore
    from ._helpers.response_sources import load_generated_response_rows, load_graded_response_rows
    from ._helpers.schemas import repo_root, resolve_repo_path
    from ._helpers.run_creation import load_questions, response_docs, validate_evaluated_source_questions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--responses-file", help="Raw generated responses (.json, .csv, .xlsx, or .xls).")
    source.add_argument("--evaluated-csv", help="Evaluated response CSV with ID, Question, Model, and Response columns.")
    parser.add_argument("--dataset", required=True, help="TRAP-QA XLSX dataset used for questions, categories, and rubrics.")
    parser.add_argument("--project-name", required=True, help="New immutable Firestore run ID.")
    parser.add_argument("--participants", type=int, required=True, help="Number of human graders.")
    parser.add_argument("--tasks-per-participant", type=int, required=True, help="Assigned responses per grader.")
    parser.add_argument("--responses-per-model", type=int, default=None, help="Optional per-model target for each grader.")
    parser.add_argument("--sampling-plan", help="Optional constrained sampling-plan JSON.")
    parser.add_argument("--sampling-decider-csv", action="append", default=[], help="Optional graded CSV used only by a constrained sampling plan.")
    parser.add_argument("--decider-disagreement-policy", choices=("error", "include-all"), default="error")
    parser.add_argument("--sampling-seed", type=int, default=None)
    parser.add_argument("--code-seed", type=int, default=None, help="Optional deterministic participant-code seed.")
    parser.add_argument("--service-account", default=None, help="Optional service-account JSON; otherwise uses FIREBASE_SERVICE_ACCOUNT from .env.")
    parser.add_argument("--expected-firebase-project", default="trap-qa-human-evaluations-2", help="Safety check before a real Firestore write.")
    parser.add_argument("--output-dir", default=None, help="Local setup-output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Validate locally only; never contacts Firebase or writes files.")
    return parser.parse_args()


def validate_locally(args: argparse.Namespace) -> tuple[Path, Path, int, int]:
    dataset = resolve_repo_path(args.dataset)
    source = resolve_repo_path(args.responses_file or args.evaluated_csv)
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    if not source.is_file():
        raise FileNotFoundError(f"Response source not found: {source}")
    if args.participants <= 0 or args.tasks_per_participant <= 0:
        raise ValueError("--participants and --tasks-per-participant must both be positive.")
    if args.responses_per_model is not None and args.responses_per_model <= 0:
        raise ValueError("--responses-per-model must be positive when supplied.")
    if args.sampling_decider_csv and not args.sampling_plan:
        raise ValueError("--sampling-decider-csv requires --sampling-plan.")
    if args.decider_disagreement_policy != "error" and not args.sampling_plan:
        raise ValueError("--decider-disagreement-policy requires --sampling-plan.")
    if args.sampling_plan and not resolve_repo_path(args.sampling_plan).is_file():
        raise FileNotFoundError(f"Sampling plan not found: {resolve_repo_path(args.sampling_plan)}")
    for value in args.sampling_decider_csv:
        if not resolve_repo_path(value).is_file():
            raise FileNotFoundError(f"Sampling decider CSV not found: {resolve_repo_path(value)}")

    questions = load_questions(dataset)
    if args.responses_file:
        rows = load_generated_response_rows(source, questions)
    else:
        rows = load_graded_response_rows(source)
        validate_evaluated_source_questions(rows, questions)
    responses = response_docs(rows, questions)
    required = args.participants * args.tasks_per_participant
    if len(responses) < required:
        raise ValueError(f"Requested {required} assignments but the source has only {len(responses)} response pairs.")
    return dataset, source, len(questions), len(responses)


def legacy_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).parent / "_helpers" / "run_creation.py"),
        "--dataset", args.dataset,
        "--project-name", args.project_name,
        "--make-grading-batch",
        "--grading-participants", str(args.participants),
        "--grading-tasks-per-participant", str(args.tasks_per_participant),
        "--decider-disagreement-policy", args.decider_disagreement_policy,
    ]
    command.extend(["--responses-file", args.responses_file] if args.responses_file else ["--evaluated-csv", args.evaluated_csv])
    if args.responses_per_model is not None:
        command.extend(["--grading-responses-per-model", str(args.responses_per_model)])
    if args.sampling_plan:
        command.extend(["--grading-sampling-plan", args.sampling_plan])
    for value in args.sampling_decider_csv:
        command.extend(["--sampling-decider-csv", value])
    for flag, value in (("--sampling-seed", args.sampling_seed), ("--code-seed", args.code_seed), ("--service-account", args.service_account), ("--output-dir", args.output_dir)):
        if value is not None:
            command.extend([flag, str(value)])
    return command


def main() -> None:
    args = parse_args()
    dataset, source, question_count, response_count = validate_locally(args)
    print(f"Validated {response_count:,} response pairs across {question_count:,} questions.")
    print(f"Planned assignments: {args.participants} graders x {args.tasks_per_participant} tasks = {args.participants * args.tasks_per_participant}.")
    if args.dry_run:
        print("Dry run complete; Firebase was not contacted and no files were written.")
        return

    initialize_firestore(args.service_account)
    from firebase_admin import get_app

    if get_app().project_id != args.expected_firebase_project:
        raise RuntimeError(
            f"Configured service account initialised {get_app().project_id!r}, not "
            f"{args.expected_firebase_project!r}; refusing to create the run."
        )
    print(f"Firebase project verified: {args.expected_firebase_project}")
    subprocess.run(legacy_command(args), check=True, cwd=repo_root())


if __name__ == "__main__":
    main()
