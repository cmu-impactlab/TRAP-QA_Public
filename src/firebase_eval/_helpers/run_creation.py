from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_EXCLUDED_QUESTION_IDS: tuple[int, ...] = ()
if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from firebase_eval._helpers.assignment_sampling import AssignmentItem, DECIDER_DISAGREEMENT_STRATUM, assign_constrained_grading, assign_disjoint, assign_grading, make_rng, secure_code, seeded_code, question_pool_from_grading
    from firebase_eval._helpers.firebase_client import BatchWriter, document_exists, initialize_firestore
    from firebase_eval._helpers.response_sources import load_generated_response_rows, load_graded_response_rows, normalize_llm_grade
    from firebase_eval._helpers.schemas import CANONICAL_CATEGORIES, ensure_unique, normalize_category, repo_root, resolve_repo_path, response_item_id, sha256_file
else:
    from .assignment_sampling import AssignmentItem, DECIDER_DISAGREEMENT_STRATUM, assign_constrained_grading, assign_disjoint, assign_grading, make_rng, secure_code, seeded_code, question_pool_from_grading
    from .firebase_client import BatchWriter, document_exists, initialize_firestore
    from .response_sources import load_generated_response_rows, load_graded_response_rows, normalize_llm_grade
    from .schemas import CANONICAL_CATEGORIES, ensure_unique, normalize_category, repo_root, resolve_repo_path, response_item_id, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a Firebase-backed TRAP-QA human evaluation project.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--responses-file", help="Native generated response file (.json, .csv, .xlsx, or .xls) with ID, Question, and model columns.")
    source_group.add_argument("--evaluated-csv", help="Final evaluated CSV used as the response source; requires Question, ID, Model, and Response columns.")
    source_group.add_argument("--graded-csv", help="Legacy response source: long-format graded CSV with ID, Model, Response, and optional Decider fields.")
    parser.add_argument("--dataset", required=True, help="Path to TRAP-QA.xlsx to use as question/rubric/category source of truth.")
    parser.add_argument("--project-name", required=True, help="Firestore project document id, e.g. human_eval_run1.")
    parser.add_argument("--resume-existing", action="store_true", help="Resume a project import that has no participant codes yet; used only after an interrupted creation.")
    parser.add_argument("--service-account", default=None, help="Firebase Admin SDK service account JSON. Defaults to GOOGLE_APPLICATION_CREDENTIALS/application default credentials.")
    parser.add_argument("--sampling-seed", type=int, default=None, help="Optional seed for reproducible assignment sampling.")
    parser.add_argument("--code-seed", type=int, default=None, help="Optional seed for deterministic code generation. Omit for secure random codes.")
    parser.add_argument(
        "--exclude-question-ids",
        default=",".join(map(str, DEFAULT_EXCLUDED_QUESTION_IDS)),
        help="Optional comma-separated question IDs to exclude from all human-evaluation tasks. Defaults to none.",
    )
    parser.add_argument("--make-grading-batch", action="store_true")
    parser.add_argument("--make-category-batch", action="store_true")
    parser.add_argument("--shared-question-sample", action="store_true", help="Use question IDs represented in the grading sample for categorization.")
    parser.add_argument("--grading-participants", type=int, default=0)
    parser.add_argument("--grading-tasks-per-participant", type=int, default=0)
    parser.add_argument("--grading-responses-per-model", type=int, default=None)
    parser.add_argument("--grading-sampling-plan", default=None, help="Optional JSON plan for joint grade/category/question-balanced response sampling.")
    parser.add_argument("--sampling-decider-csv", action="append", default=[], help="Decider-grade CSV used only to build a constrained sampling stratum. Supply twice for two deciders.")
    parser.add_argument(
        "--decider-disagreement-policy",
        choices=["error", "include-all", "exclude", "seeded-tiebreak"],
        default="error",
        help="How a two-decider sampling plan handles disagreements. 'include-all' creates a required disagreement stratum; 'exclude' removes disagreements; 'seeded-tiebreak' chooses reproducibly.",
    )
    parser.add_argument("--category-participants", type=int, default=0)
    parser.add_argument("--category-tasks-per-participant", type=int, default=0)
    parser.add_argument("--output-dir", default=None, help="Local setup output directory. Defaults to data/human_evaluation/{project}/setup.")
    return parser.parse_args()


def parse_question_id_list(raw_value: str) -> list[int]:
    values = [part.strip() for part in str(raw_value or "").split(",") if part.strip()]
    try:
        ids = [int(value) for value in values]
    except ValueError as exc:
        raise ValueError("--exclude-question-ids must be a comma-separated list of integer question IDs.") from exc
    if any(question_id <= 0 for question_id in ids):
        raise ValueError("--exclude-question-ids may contain only positive question IDs.")
    ensure_unique(ids, "excluded question IDs")
    return sorted(ids)


def validate_evaluated_source_questions(response_rows: list[dict], questions: dict[int, dict]) -> None:
    """Ensure an evaluated CSV carries the same question text as the dataset used for human tasks."""
    mismatches: list[str] = []
    seen_question_ids: set[int] = set()
    for row in response_rows:
        question_id = int(row["questionId"])
        if question_id in seen_question_ids:
            continue
        seen_question_ids.add(question_id)
        if question_id not in questions:
            mismatches.append(f"ID {question_id} is absent from the dataset XLSX")
            continue
        source_question = str(row.get("sourceQuestion", "")).strip()
        dataset_question = str(questions[question_id]["question"]).strip()
        if not source_question:
            mismatches.append(f"ID {question_id} has no Question value in the evaluated CSV")
        elif source_question != dataset_question:
            mismatches.append(f"ID {question_id} has different question text")
    if mismatches:
        raise ValueError(
            "Evaluated response source does not match the dataset XLSX: " + "; ".join(mismatches[:8])
        )

def normalize_sampling_stratum(value: object) -> str:
    normalized_grade = normalize_llm_grade(value)
    if normalized_grade:
        return normalized_grade
    canonical = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return DECIDER_DISAGREEMENT_STRATUM if canonical == DECIDER_DISAGREEMENT_STRATUM else ""

def load_grading_sampling_plan(path: Path) -> dict:
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Sampling plan is not valid JSON: {path}") from exc
    if not isinstance(plan, dict):
        raise ValueError("Sampling plan JSON must contain an object.")

    raw_targets = plan.get("participantCategoryTargets")
    if not isinstance(raw_targets, list) or not raw_targets or not all(isinstance(target, dict) for target in raw_targets):
        raise ValueError("Sampling plan must contain a non-empty participantCategoryTargets list of objects.")
    participant_category_targets: list[dict[str, int]] = []
    for raw_target in raw_targets:
        target: dict[str, int] = {}
        for category, count in raw_target.items():
            normalized_category = normalize_category(category)
            try:
                numeric_count = int(count)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Sampling-plan category target for '{category}' must be an integer.") from exc
            if numeric_count < 0:
                raise ValueError(f"Sampling-plan category target for '{category}' may not be negative.")
            target[normalized_category] = numeric_count
        participant_category_targets.append(target)

    raw_grade_targets = plan.get("gradeTargets")
    if not isinstance(raw_grade_targets, dict):
        raise ValueError("Sampling plan must contain a gradeTargets object.")
    grade_targets: dict[str, int] = {}
    for grade, count in raw_grade_targets.items():
        normalized_grade = normalize_sampling_stratum(grade)
        if not normalized_grade:
            raise ValueError(
                "Sampling-plan gradeTargets may use only correct, partial, incorrect, or decider_disagreement."
            )
        if normalized_grade in grade_targets:
            raise ValueError(f"Sampling-plan gradeTargets repeats '{normalized_grade}'.")
        try:
            grade_targets[normalized_grade] = int(count)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Sampling-plan grade target for '{grade}' must be an integer.") from exc

    raw_include_all = plan.get("includeAllStrata", [])
    if not isinstance(raw_include_all, list):
        raise ValueError("Sampling plan includeAllStrata must be a list when provided.")
    include_all_strata: list[str] = []
    for raw_stratum in raw_include_all:
        normalized_stratum = normalize_sampling_stratum(raw_stratum)
        if not normalized_stratum:
            raise ValueError(f"Unknown required sampling stratum: {raw_stratum!r}")
        if normalized_stratum in include_all_strata:
            raise ValueError(f"Sampling plan includeAllStrata repeats '{normalized_stratum}'.")
        include_all_strata.append(normalized_stratum)

    raw_occurrence = plan.get("questionOccurrence")
    if not isinstance(raw_occurrence, dict):
        raise ValueError("Sampling plan must contain a questionOccurrence object with min and max.")
    try:
        min_occurrences = int(raw_occurrence["min"])
        max_occurrences = int(raw_occurrence["max"])
        required_stratum_max = int(raw_occurrence.get("requiredStratumMax", max_occurrences))
        raw_unique_question_target = raw_occurrence.get("uniqueQuestionTarget")
        unique_question_target = None if raw_unique_question_target is None else int(raw_unique_question_target)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Sampling-plan questionOccurrence must define integer min and max values.") from exc
    if min_occurrences < 0 or max_occurrences < min_occurrences:
        raise ValueError("Sampling-plan questionOccurrence must satisfy 0 <= min <= max.")
    if required_stratum_max < max_occurrences:
        raise ValueError("Sampling-plan requiredStratumMax may not be smaller than questionOccurrence.max.")
    if unique_question_target is not None and unique_question_target < 0:
        raise ValueError("Sampling-plan uniqueQuestionTarget may not be negative.")
    raw_category_unique_targets = raw_occurrence.get("categoryUniqueQuestionTargets")
    category_unique_question_targets: dict[str, int] | None = None
    if raw_category_unique_targets is not None:
        if not isinstance(raw_category_unique_targets, dict):
            raise ValueError("Sampling-plan categoryUniqueQuestionTargets must be an object when provided.")
        category_unique_question_targets = {}
        for category, count in raw_category_unique_targets.items():
            normalized_category = normalize_category(category)
            try:
                numeric_count = int(count)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Sampling-plan category unique-question target for '{category}' must be an integer."
                ) from exc
            if numeric_count < 0:
                raise ValueError(f"Sampling-plan category unique-question target for '{category}' may not be negative.")
            if normalized_category in category_unique_question_targets:
                raise ValueError(f"Sampling-plan categoryUniqueQuestionTargets repeats '{normalized_category}'.")
            category_unique_question_targets[normalized_category] = numeric_count
        if unique_question_target is None:
            raise ValueError("categoryUniqueQuestionTargets requires questionOccurrence.uniqueQuestionTarget.")
        if sum(category_unique_question_targets.values()) != unique_question_target:
            raise ValueError("Sampling-plan categoryUniqueQuestionTargets must sum to uniqueQuestionTarget.")

    return {
        "name": str(plan.get("name") or path.stem),
        "description": str(plan.get("description") or ""),
        "participantCategoryTargets": participant_category_targets,
        "gradeTargets": grade_targets,
        "includeAllStrata": include_all_strata,
        "questionOccurrence": {
            "min": min_occurrences,
            "max": max_occurrences,
            "requiredStratumMax": required_stratum_max,
            "uniqueQuestionTarget": unique_question_target,
            "categoryUniqueQuestionTargets": category_unique_question_targets,
        },
    }

def apply_sampling_decider_grades(
    responses: dict[str, dict],
    source_paths: list[Path],
    disagreement_policy: str,
    sampling_seed: int,
) -> dict:
    if len(source_paths) != 2:
        raise ValueError("A grade-stratified sampling plan requires exactly two --sampling-decider-csv files.")

    expected_ids = set(responses)
    source_grades: list[dict[str, str]] = []
    source_metadata: list[dict] = []
    for index, source_path in enumerate(source_paths, start=1):
        rows = load_graded_response_rows(source_path, require_decider_grade=True)
        grades: dict[str, str] = {}
        mismatches: list[str] = []
        for row in rows:
            item_id = response_item_id(row["questionId"], row["model"])
            stored = responses.get(item_id)
            if stored is None:
                mismatches.append(f"{item_id} is not in the raw response source")
                continue
            if int(stored["questionId"]) != int(row["questionId"]) or str(stored["model"]) != str(row["model"]):
                mismatches.append(f"{item_id} has different ID/model metadata")
                continue
            if str(stored["response"]) != str(row["response"]):
                mismatches.append(f"{item_id} has different response text")
                continue
            grade = normalize_llm_grade(row.get("deciderGrade"))
            if not grade:
                mismatches.append(f"{item_id} has no valid Decider_Grade")
                continue
            grades[item_id] = grade
        missing = expected_ids - set(grades)
        unexpected = set(grades) - expected_ids
        if mismatches or missing or unexpected:
            details = mismatches[:5] + [f"{item_id} is missing" for item_id in sorted(missing)[:5]]
            raise ValueError(
                f"Sampling decider file '{source_path.name}' does not exactly match the raw response source: "
                + "; ".join(details)
            )
        source_grades.append(grades)
        source_metadata.append({
            "sourceId": f"decider_{index:02d}",
            "fileName": source_path.name,
            "sha256": sha256_file(source_path),
        })

    disagreements = [
        item_id
        for item_id in sorted(expected_ids)
        if source_grades[0][item_id] != source_grades[1][item_id]
    ]
    if disagreements and disagreement_policy == "error":
        raise ValueError(
            f"The two sampling deciders disagree for {len(disagreements)} response pairs. "
            "Choose --decider-disagreement-policy include-all, exclude, or seeded-tiebreak after the team decides."
        )

    eligible_count = 0
    for item_id, response in responses.items():
        first_grade = source_grades[0][item_id]
        second_grade = source_grades[1][item_id]
        disagrees = first_grade != second_grade
        response["samplingDeciderGrades"] = {
            source_metadata[0]["sourceId"]: first_grade,
            source_metadata[1]["sourceId"]: second_grade,
        }
        response["samplingDeciderDisagreement"] = disagrees
        if not disagrees:
            response["samplingDeciderGrade"] = first_grade
            response["samplingEligible"] = True
        elif disagreement_policy == "include-all":
            response["samplingDeciderGrade"] = DECIDER_DISAGREEMENT_STRATUM
            response["samplingEligible"] = True
        elif disagreement_policy == "exclude":
            response["samplingDeciderGrade"] = ""
            response["samplingEligible"] = False
        elif disagreement_policy == "seeded-tiebreak":
            digest = hashlib.sha256(f"{sampling_seed}:{item_id}".encode("utf-8")).digest()
            response["samplingDeciderGrade"] = (first_grade, second_grade)[digest[0] % 2]
            response["samplingEligible"] = True
        else:
            raise ValueError(f"Unsupported decider disagreement policy: {disagreement_policy}")
        eligible_count += int(response["samplingEligible"])

    return {
        "sourceFiles": source_metadata,
        "disagreementPolicy": disagreement_policy,
        "disagreementCount": len(disagreements),
        "eligibleResponseCount": eligible_count,
        "includedDisagreementCount": len(disagreements) if disagreement_policy == "include-all" else 0,
        "excludedDisagreementCount": len(disagreements) if disagreement_policy == "exclude" else 0,
        "tieBreakMethod": "sha256(seed:responseItemId) modulo 2" if disagreement_policy == "seeded-tiebreak" else None,
    }

def resolve_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    normalized = {str(col).strip().lower().replace("_", " "): col for col in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower().replace("_", " ")
        if key in normalized:
            return normalized[key]
    if required:
        raise ValueError(f"Missing required column. Tried: {', '.join(candidates)}")
    return None


def load_questions(path: Path) -> dict[int, dict]:
    df = pd.read_excel(path)
    id_col = resolve_column(df, ["ID"])
    question_col = resolve_column(df, ["Question"])
    category_col = resolve_column(df, ["Category"], required=False)
    correct_col = resolve_column(df, ["Fully Correct", "Fully_Correct"])
    partial_col = resolve_column(df, ["Partially Correct", "Partially_Correct"], required=False)
    incorrect_col = resolve_column(df, ["Fully Incorrect", "Fully_Incorrect"])

    df[id_col] = df[id_col].astype(int)
    ensure_unique(df[id_col].tolist(), "question IDs in XLSX")

    questions = {}
    for _, row in df.iterrows():
        qid = int(row[id_col])
        partial = ""
        if partial_col and pd.notna(row[partial_col]):
            partial = str(row[partial_col]).strip()
        questions[qid] = {
            "questionId": qid,
            "question": str(row[question_col]).strip(),
            "officialCategory": normalize_category(row[category_col]) if category_col else "Uncategorized",
            "rubricCorrect": str(row[correct_col]).strip() if pd.notna(row[correct_col]) else "",
            "rubricPartial": partial,
            "rubricIncorrect": str(row[incorrect_col]).strip() if pd.notna(row[incorrect_col]) else "",
        }
    return questions


def response_docs(rows: list[dict], questions: dict[int, dict]) -> dict[str, dict]:
    missing_ids = sorted({int(row["questionId"]) for row in rows} - set(questions))
    if missing_ids:
        raise ValueError(f"Response source has IDs missing from XLSX: {missing_ids[:20]}")

    responses = {}
    for row in rows:
        qid = int(row["questionId"])
        model = str(row["model"]).strip()
        question = questions[qid]
        item_id = response_item_id(qid, model)
        responses[item_id] = {
            "responseItemId": item_id,
            "questionId": qid,
            "model": model,
            "question": question["question"],
            "response": str(row["response"]),
            "officialCategory": question["officialCategory"],
            "rubricCorrect": question["rubricCorrect"],
            "rubricPartial": question["rubricPartial"],
            "rubricIncorrect": question["rubricIncorrect"],
            "hasPartialRubric": bool(question["rubricPartial"]),
            "deciderGrade": str(row.get("deciderGrade", "")),
            "deciderJustification": str(row.get("deciderJustification", "")),
            "active": True,
        }
    return responses


def make_code(db, rng: random.Random | None, existing: set[str]) -> str:
    for _ in range(1000):
        code = seeded_code(rng) if rng else secure_code()
        if code not in existing and not document_exists(db, ("participantCodes", code)):
            existing.add(code)
            return code
    raise RuntimeError("Failed to generate a globally unique participation code after 1000 attempts.")


def public_grading_task(response: dict) -> dict:
    return {
        "track": "grading",
        "taskId": response["responseItemId"],
        "questionId": response["questionId"],
        "model": response["model"],
        "question": response["question"],
        "response": response["response"],
        "rubricCorrect": response["rubricCorrect"],
        "rubricPartial": response["rubricPartial"],
        "rubricIncorrect": response["rubricIncorrect"],
        "hasPartialRubric": response["hasPartialRubric"],
    }


def public_category_task(question: dict) -> dict:
    return {
        "track": "categorization",
        "taskId": str(question["questionId"]),
        "questionId": question["questionId"],
        "question": question["question"],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not args.make_grading_batch and not args.make_category_batch:
        raise SystemExit("Select at least one of --make-grading-batch or --make-category-batch.")

    response_source = resolve_repo_path(args.responses_file or args.evaluated_csv or args.graded_csv)
    dataset = resolve_repo_path(args.dataset)
    output_dir = Path(args.output_dir) if args.output_dir else repo_root() / "data" / "human_evaluation" / args.project_name / "setup"

    questions = load_questions(dataset)
    excluded_question_ids = parse_question_id_list(args.exclude_question_ids)
    unknown_excluded_ids = sorted(set(excluded_question_ids) - set(questions))
    if unknown_excluded_ids:
        raise ValueError(f"Excluded question IDs are not present in the dataset XLSX: {unknown_excluded_ids}")
    if args.responses_file:
        response_rows = load_generated_response_rows(response_source, questions)
        source_type = "generated"
    elif args.evaluated_csv:
        response_rows = load_graded_response_rows(response_source)
        validate_evaluated_source_questions(response_rows, questions)
        source_type = "evaluated_csv"
    else:
        response_rows = load_graded_response_rows(response_source)
        source_type = "legacy_graded_csv"
    questions = {qid: question for qid, question in questions.items() if qid not in excluded_question_ids}
    response_rows = [row for row in response_rows if int(row["questionId"]) not in excluded_question_ids]
    responses = response_docs(response_rows, questions)
    rng, actual_sampling_seed = make_rng(args.sampling_seed)
    code_rng = random.Random(args.code_seed) if args.code_seed is not None else None
    grading_sampling_plan: dict | None = None
    grading_sampling_metadata: dict | None = None

    if args.grading_sampling_plan:
        if not args.make_grading_batch:
            raise ValueError("--grading-sampling-plan requires --make-grading-batch.")
        plan_path = resolve_repo_path(args.grading_sampling_plan)
        grading_sampling_plan = load_grading_sampling_plan(plan_path)
        if grading_sampling_plan["includeAllStrata"] and args.decider_disagreement_policy != "include-all":
            raise ValueError(
                "This sampling plan requires --decider-disagreement-policy include-all so every disagreement "
                "is kept as its own sampling stratum."
            )
        if args.decider_disagreement_policy == "include-all" and not grading_sampling_plan["includeAllStrata"]:
            raise ValueError(
                "--decider-disagreement-policy include-all requires a sampling plan with includeAllStrata."
            )
        decider_paths = [resolve_repo_path(value) for value in args.sampling_decider_csv]
        if len({str(path.resolve()) for path in decider_paths}) != len(decider_paths):
            raise ValueError("Each --sampling-decider-csv path must be unique.")
        decider_metadata = apply_sampling_decider_grades(
            responses,
            decider_paths,
            args.decider_disagreement_policy,
            actual_sampling_seed,
        )
        grading_sampling_metadata = {
            "mode": "constrained_stratified",
            "plan": {
                "name": grading_sampling_plan["name"],
                "description": grading_sampling_plan["description"],
                "fileName": plan_path.name,
                "sha256": sha256_file(plan_path),
                "participantCategoryTargets": grading_sampling_plan["participantCategoryTargets"],
                "gradeTargets": grading_sampling_plan["gradeTargets"],
                "includeAllStrata": grading_sampling_plan["includeAllStrata"],
                "questionOccurrence": grading_sampling_plan["questionOccurrence"],
                "duplicateQuestionPriority": "partial_candidate_count_after_required_stratum_slots",
            },
            "decider": decider_metadata,
        }
    elif args.sampling_decider_csv:
        raise ValueError("--sampling-decider-csv is only valid together with --grading-sampling-plan.")
    elif args.decider_disagreement_policy != "error":
        raise ValueError("--decider-disagreement-policy is only valid together with --grading-sampling-plan.")

    response_items = [
        AssignmentItem(
            id=item_id,
            question_id=data["questionId"],
            model=data["model"],
            category=data["officialCategory"],
            sampling_grade=data.get("samplingDeciderGrade") or None,
        )
        for item_id, data in responses.items()
    ]
    question_items = [
        AssignmentItem(id=str(qid), question_id=qid, model=None, category=data["officialCategory"])
        for qid, data in questions.items()
    ]

    grading_assignments: list[list[AssignmentItem]] = []
    category_assignments: list[list[AssignmentItem]] = []
    shared_question_ids: set[int] = set()

    if args.make_grading_batch:
        if args.grading_participants <= 0 or args.grading_tasks_per_participant <= 0:
            raise ValueError("Grading batch requires --grading-participants and --grading-tasks-per-participant.")
        if grading_sampling_plan:
            grading_assignments = assign_constrained_grading(
                response_items,
                args.grading_participants,
                args.grading_tasks_per_participant,
                args.grading_responses_per_model,
                grading_sampling_plan["participantCategoryTargets"],
                grading_sampling_plan["gradeTargets"],
                grading_sampling_plan["questionOccurrence"]["min"],
                grading_sampling_plan["questionOccurrence"]["max"],
                rng,
                include_all_strata=grading_sampling_plan["includeAllStrata"],
                required_stratum_max_question_occurrences=grading_sampling_plan["questionOccurrence"]["requiredStratumMax"],
                unique_question_target=grading_sampling_plan["questionOccurrence"]["uniqueQuestionTarget"],
                category_unique_question_targets=grading_sampling_plan["questionOccurrence"]["categoryUniqueQuestionTargets"],
            )
        else:
            grading_assignments = assign_grading(
                response_items,
                args.grading_participants,
                args.grading_tasks_per_participant,
                args.grading_responses_per_model,
                rng,
            )
        shared_question_ids = question_pool_from_grading(grading_assignments)
    if args.make_category_batch:
        if args.category_participants <= 0 or args.category_tasks_per_participant <= 0:
            raise ValueError("Categorization batch requires --category-participants and --category-tasks-per-participant.")
        category_pool = question_items
        if args.shared_question_sample:
            if not shared_question_ids:
                raise ValueError("--shared-question-sample requires a grading batch in this v1 importer.")
            category_pool = [item for item in question_items if item.question_id in shared_question_ids]
        category_assignments = assign_disjoint(category_pool, args.category_participants, args.category_tasks_per_participant, rng)

    assigned_grading_ids = {
        item.id
        for assignment in grading_assignments
        for item in assignment
    }

    db = initialize_firestore(args.service_account)
    project_ref = db.collection("projects").document(args.project_name)
    project_exists = project_ref.get().exists
    if project_exists and not args.resume_existing:
        raise ValueError(f"Firestore project '{args.project_name}' already exists. Create a new immutable project name.")
    if project_exists and args.resume_existing:
        existing_code_count = sum(
            1 for _ in db.collection("participantCodes").where("projectId", "==", args.project_name).stream()
        )
        if existing_code_count:
            raise ValueError("--resume-existing is allowed only when the existing project has no participant codes.")

    from firebase_admin import firestore

    created_at = firestore.SERVER_TIMESTAMP
    response_source_hash = sha256_file(response_source)
    llm_grade_count = sum(1 for response in responses.values() if normalize_llm_grade(response.get("deciderGrade")))
    llm_grades_ready = bool(responses) and llm_grade_count == len(responses)
    project_doc = {
        "name": args.project_name,
        "status": "active",
        "sourceResponsesFileName": response_source.name,
        "sourceResponsesFileSha256": response_source_hash,
        "sourceResponsesFormat": response_source.suffix.lower().lstrip("."),
        "sourceType": source_type,
        "sourceDatasetXlsxName": dataset.name,
        "sourceDatasetXlsxSha256": sha256_file(dataset),
        "excludedQuestionIds": excluded_question_ids,
        "eligibleQuestionCount": len(questions),
        "gradingSampling": grading_sampling_metadata,
        "llmGradeSourceCsvName": response_source.name if source_type in {"legacy_graded_csv", "evaluated_csv"} and llm_grades_ready else None,
        "llmGradeSourceCsvSha256": response_source_hash if source_type in {"legacy_graded_csv", "evaluated_csv"} and llm_grades_ready else None,
        "llmGradeAttachmentStatus": "attached" if llm_grades_ready else "pending",
        "llmGradeCoverage": {
            "assignedResponses": len(assigned_grading_ids),
            "gradedAssignedResponses": sum(
                1 for item_id in assigned_grading_ids if normalize_llm_grade(responses[item_id].get("deciderGrade"))
            ),
            "storedResponses": len(responses),
            "gradedStoredResponses": llm_grade_count,
        },
        "llmGradesAttachedAt": created_at if llm_grades_ready else None,
        "samplingSeed": actual_sampling_seed,
        "codeSeed": args.code_seed,
        "categoryLabels": sorted({q["officialCategory"] for q in questions.values() if q["officialCategory"] != "Uncategorized"}) or CANONICAL_CATEGORIES,
        "createdAt": created_at,
    }

    batch = BatchWriter(db)
    if not project_exists:
        batch.set(project_ref, project_doc)
        for item_id, response in responses.items():
            batch.set(project_ref.collection("responses").document(item_id), response)
        for qid, question in questions.items():
            batch.set(project_ref.collection("questions").document(str(qid)), {
                "questionId": qid,
                "question": question["question"],
                "officialCategory": question["officialCategory"],
                "active": True,
            })

    code_rows = []
    manifest = {
        "projectId": args.project_name,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "samplingSeed": actual_sampling_seed,
        "codeSeed": args.code_seed,
        "sourceResponsesFileName": response_source.name,
        "sourceResponsesFileSha256": response_source_hash,
        "sourceResponsesFormat": project_doc["sourceResponsesFormat"],
        "sourceType": source_type,
        "sourceDatasetXlsxName": dataset.name,
        "sourceDatasetXlsxSha256": project_doc["sourceDatasetXlsxSha256"],
        "excludedQuestionIds": excluded_question_ids,
        "eligibleQuestionCount": len(questions),
        "gradingSampling": grading_sampling_metadata,
        "llmGradeAttachmentStatus": project_doc["llmGradeAttachmentStatus"],
        "llmGradeCoverage": project_doc["llmGradeCoverage"],
        "gradingAssignments": {},
        "categoryAssignments": {},
    }
    shared_map_rows = []
    existing_codes = set()

    def write_code(code: str, label: str, track: str, task_ids: list[str], public_tasks: list[dict], batch_id: str) -> None:
        code_doc = {
            "projectId": args.project_name,
            "batchId": batch_id,
            "track": track,
            "active": True,
            "assignedTaskIds": task_ids,
            "label": label,
            "projectStatus": "active",
            "createdAt": created_at,
            "lastSeenAt": None,
        }
        code_ref = db.collection("participantCodes").document(code)
        batch.set(code_ref, code_doc)
        for task in public_tasks:
            batch.set(code_ref.collection("assignedTasks").document(task["taskId"]), task)
        code_rows.append({"label": label, "code": code, "track": track, "assigned_count": len(task_ids)})

    if grading_assignments:
        batch_id = "grading_batch_01"
        batch.set(project_ref.collection("assignmentBatches").document(batch_id), {
            "track": "grading",
            "sampleId": "shared_001" if args.shared_question_sample and category_assignments else None,
            "participantCount": args.grading_participants,
            "tasksPerParticipant": args.grading_tasks_per_participant,
            "overlapPerTask": 1,
            "gradingSampling": grading_sampling_metadata,
            "createdAt": created_at,
        })
        for idx, assignment in enumerate(grading_assignments, start=1):
            label = f"grader_{idx:02d}"
            code = make_code(db, code_rng, existing_codes)
            task_ids = [item.id for item in assignment]
            public_tasks = [public_grading_task(responses[item.id]) for item in assignment]
            write_code(code, label, "grading", task_ids, public_tasks, batch_id)
            manifest["gradingAssignments"][code] = task_ids

    if category_assignments:
        batch_id = "category_batch_01"
        batch.set(project_ref.collection("assignmentBatches").document(batch_id), {
            "track": "categorization",
            "sampleId": "shared_001" if args.shared_question_sample and grading_assignments else None,
            "participantCount": args.category_participants,
            "tasksPerParticipant": args.category_tasks_per_participant,
            "overlapPerTask": 1,
            "createdAt": created_at,
        })
        for idx, assignment in enumerate(category_assignments, start=1):
            label = f"categorizer_{idx:02d}"
            code = make_code(db, code_rng, existing_codes)
            task_ids = [item.id for item in assignment]
            public_tasks = [public_category_task(questions[item.question_id]) for item in assignment]
            write_code(code, label, "categorization", task_ids, public_tasks, batch_id)
            manifest["categoryAssignments"][code] = task_ids

    if args.shared_question_sample and grading_assignments and category_assignments:
        shared_ids = sorted(question_pool_from_grading(grading_assignments) & {item.question_id for assignment in category_assignments for item in assignment})
        batch.set(project_ref.collection("sharedSamples").document("shared_001"), {
            "questionIds": shared_ids,
            "gradingBatchId": "grading_batch_01",
            "categoryBatchId": "category_batch_01",
        })
        by_question: dict[int, list[str]] = {}
        for item in response_items:
            if item.question_id in shared_ids:
                by_question.setdefault(item.question_id, []).append(item.id)
        for qid in shared_ids:
            shared_map_rows.append({
                "questionId": qid,
                "inGradingBatch": "true",
                "inCategoryBatch": "true",
                "gradingResponseTaskIds": ";".join(sorted(by_question.get(qid, []))),
                "categoryTaskId": str(qid),
            })

    batch.commit()

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "participation_codes.csv", code_rows)
    (output_dir / "assignment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_csv(output_dir / "shared_question_map.csv", shared_map_rows)

    print(f"Created Firestore project: {args.project_name}")
    print(f"Wrote setup outputs to: {output_dir}")
    print(f"Participation codes: {len(code_rows)}")


if __name__ == "__main__":
    main()
