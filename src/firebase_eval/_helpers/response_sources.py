from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .schemas import ensure_unique, response_item_id


VALID_GRADES = {"correct", "partial", "incorrect"}
_GRADE_ALIASES = {
    "fully correct": "correct",
    "partially correct": "partial",
    "fully incorrect": "incorrect",
    "wrong": "incorrect",
}


def normalize_llm_grade(value: Any) -> str:
    """Normalize a final LLM grade, returning an empty string when it is unusable."""
    clean = str(value or "").strip().lower()
    clean = _GRADE_ALIASES.get(clean, clean)
    return clean if clean in VALID_GRADES else ""


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Response source must be a generated .json, .csv, .xlsx, or .xls file.")


def _clean_response(value: Any, label: str) -> str:
    if pd.isna(value):
        raise ValueError(f"Missing response for {label}.")
    response = str(value)
    if not response.strip():
        raise ValueError(f"Blank response for {label}.")
    if response.lstrip().upper().startswith("ERROR:"):
        raise ValueError(f"Inference error response for {label}: {response[:120]}")
    return response


def _require_columns(df: pd.DataFrame, required: set[str], source_label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_label} is missing required columns: {', '.join(sorted(missing))}")


def load_generated_response_rows(path: Path, questions: dict[int, dict]) -> list[dict[str, Any]]:
    """Flatten a native generated-response table into ID/model/response rows."""
    df = _read_table(path)
    _require_columns(df, {"ID", "Question"}, "Generated response file")

    try:
        df["ID"] = df["ID"].astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("Generated response file has a non-integer ID value.") from exc
    ensure_unique(df["ID"].tolist(), "question IDs in generated response file")

    metadata_columns = {"ID", "Question", "Category"}
    model_columns = [str(column) for column in df.columns if str(column) not in metadata_columns]
    if not model_columns:
        raise ValueError("Generated response file has no model response columns.")

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        question_id = int(row["ID"])
        if question_id not in questions:
            raise ValueError(f"Generated response file has ID {question_id}, which is absent from the dataset XLSX.")
        source_question = "" if pd.isna(row["Question"]) else str(row["Question"]).strip()
        dataset_question = str(questions[question_id]["question"]).strip()
        if source_question != dataset_question:
            raise ValueError(
                f"Question text mismatch for ID {question_id}. Generate responses from the same finalized XLSX used for import."
            )
        for model in model_columns:
            response = _clean_response(row[model], f"ID {question_id}, model '{model}'")
            rows.append({
                "questionId": question_id,
                "model": model.strip(),
                "response": response,
                "deciderGrade": "",
                "deciderJustification": "",
            })

    ensure_unique(
        [response_item_id(row["questionId"], row["model"]) for row in rows],
        "response item IDs in generated response file",
    )
    return rows


def load_graded_response_rows(path: Path, require_decider_grade: bool = False) -> list[dict[str, Any]]:
    """Load the long-format LLM grader output used for legacy imports or grade attachment."""
    df = pd.read_csv(path)
    _require_columns(df, {"ID", "Model", "Response"}, "Graded CSV")
    if require_decider_grade:
        _require_columns(df, {"Decider_Grade"}, "Graded CSV")

    try:
        df["ID"] = df["ID"].astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("Graded CSV has a non-integer ID value.") from exc

    duplicate_rows = df.duplicated(subset=["ID", "Model"], keep=False)
    if duplicate_rows.any():
        sample = df.loc[duplicate_rows, ["ID", "Model"]].head(10).to_dict("records")
        raise ValueError(f"Duplicate ID+Model rows in graded CSV: {sample}")

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        question_id = int(row["ID"])
        model = str(row["Model"]).strip()
        if not model:
            raise ValueError(f"Blank Model value for ID {question_id} in graded CSV.")
        response = _clean_response(row["Response"], f"ID {question_id}, model '{model}'")
        raw_grade = row.get("Decider_Grade", "")
        raw_justification = row.get("Decider_Justification", "")
        source_question = row.get("Question", "")
        rows.append({
            "questionId": question_id,
            "model": model,
            "response": response,
            "sourceQuestion": "" if pd.isna(source_question) else str(source_question),
            "deciderGrade": normalize_llm_grade(raw_grade),
            "deciderJustification": "" if pd.isna(raw_justification) else str(raw_justification).strip(),
        })

    ensure_unique(
        [response_item_id(row["questionId"], row["model"]) for row in rows],
        "response item IDs in graded CSV",
    )
    return rows
