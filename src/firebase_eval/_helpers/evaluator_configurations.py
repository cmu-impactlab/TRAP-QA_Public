"""Build a portable JSON human-analysis bundle with all evaluator configurations."""
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "data" / "human_evaluation" / "result.json"
DEFAULT_OUTPUT = ROOT / "data" / "human_evaluation" / "result.json"
VALID_GRADES = {"correct", "partial", "incorrect"}

# The rubrics are released in data/raw/TRAP-QA.xlsx only. The bundle never carries a copy;
# viewer/human_evaluation_viewer.html reads them from the workbook.
RUBRIC_FIELDS = ("rubricCorrect", "rubricPartial", "rubricIncorrect")

# Run folders and public bundle metadata use the same cost-tier terminology.
ROTATIONS = (
    {"run": "high-cost-claude", "costTier": "high", "decider": "anthropic/claude-opus-4.8", "display": "Claude"},
    {"run": "high-cost-gemini", "costTier": "high", "decider": "google/gemini-3.5-flash", "display": "Gemini"},
    {"run": "high-cost-glm", "costTier": "high", "decider": "z-ai/glm-5.2", "display": "GLM"},
    {"run": "high-cost-gpt", "costTier": "high", "decider": "openai/gpt-5.5", "display": "GPT"},
    {"run": "low-cost-gemma", "costTier": "low", "decider": "google/gemma-4-31b-it", "display": "Gemma"},
    {"run": "low-cost-gpt-oss", "costTier": "low", "decider": "openai/gpt-oss-20b", "display": "GPT-OSS"},
    {"run": "low-cost-qwen", "costTier": "low", "decider": "qwen/qwen3.6-27b", "display": "Qwen"},
    {"run": "low-cost-tencent", "costTier": "low", "decider": "tencent/hy3", "display": "HY3"},
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help=f"Input bundle (default: {DEFAULT_INPUT})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"Output JSON bundle (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output file.")
    parser.add_argument("--dry-run", action="store_true", help="Validate all inputs and report the planned output without writing it.")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def grade(value: Any) -> str:
    value = str(value or "").strip().lower()
    if value not in VALID_GRADES:
        raise ValueError(f"Invalid grade {value!r}; expected one of {sorted(VALID_GRADES)}")
    return value


def pair_key(question_id: Any, model: Any) -> tuple[int, str]:
    try:
        numeric = float(str(question_id).strip())
    except ValueError as exc:
        raise ValueError(f"Invalid question ID {question_id!r}") from exc
    if not numeric.is_integer():
        raise ValueError(f"Question ID must be an integer, got {question_id!r}")
    model = str(model or "").strip()
    if not model:
        raise ValueError("Response pair has a blank candidate model")
    return int(numeric), model


def config_key(spec: dict[str, str], mode: str) -> str:
    return f"{spec['costTier']}Cost{''.join(ch for ch in spec['display'] if ch.isalnum())}{mode.title()}"


def config_label(spec: dict[str, str], mode: str) -> str:
    cost = "High-cost" if spec["costTier"] == "high" else "Low-cost"
    if mode == "individual":
        return f"{cost} individual / {spec['display']}"
    return f"{cost} jury / {spec['display']} decider"


def csv_path(spec: dict[str, str]) -> Path:
    run = spec["run"]
    return ROOT / "data" / "evaluated" / run / f"graded_{run}.csv"


def read_rotation(spec: dict[str, str]) -> dict[tuple[int, str], dict[str, Any]]:
    path = csv_path(spec)
    if not path.exists():
        raise FileNotFoundError(f"Missing completed rotation CSV: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Rotation CSV is empty: {path}")
    required = {
        "ID", "Question", "Category", "Model", "Response", "Decider_Model", "Decider_Grade",
        "Judge1_Model", "Judge1_Grade", "Judge2_Model", "Judge2_Grade", "Judge3_Model", "Judge3_Grade",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")

    result: dict[tuple[int, str], dict[str, Any]] = {}
    for raw in rows:
        key = pair_key(raw["ID"], raw["Model"])
        if key in result:
            raise ValueError(f"{path.name} has duplicate ID/model pair {key}")
        decider_model = str(raw["Decider_Model"] or "").strip()
        if decider_model != spec["decider"]:
            raise ValueError(f"{path.name} has decider {decider_model!r}; expected {spec['decider']!r}")
        judges = []
        for number in (1, 2, 3):
            judges.append({
                "model": str(raw[f"Judge{number}_Model"] or "").strip(),
                "grade": grade(raw[f"Judge{number}_Grade"]),
                "justification": str(raw.get(f"Judge{number}_Justification") or ""),
            })
        result[key] = {
            "question": str(raw["Question"] or ""),
            "category": str(raw["Category"] or ""),
            "response": str(raw["Response"] or ""),
            "judges": judges,
            "decider": {
                "model": decider_model,
                "grade": grade(raw["Decider_Grade"]),
                "justification": str(raw.get("Decider_Justification") or ""),
            },
        }
    return result


def verify_pair_coverage(expected: set[tuple[int, str]], sources: dict[str, dict[tuple[int, str], dict[str, Any]]]) -> None:
    for run, rows in sources.items():
        found = set(rows)
        missing, extra = expected - found, found - expected
        if missing or extra:
            raise ValueError(f"{run} does not match the bundle's fullRows: missing={len(missing)}, extra={len(extra)}")


def build_individual_sources(
    expected: set[tuple[int, str]], sources: dict[str, dict[tuple[int, str], dict[str, Any]]]
) -> dict[str, dict[tuple[int, str], dict[str, Any]]]:
    """Recover each evaluator's individual grade from its judge role in other rotations."""
    candidates: dict[str, dict[tuple[int, str], list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rows in sources.values():
        for key, row in rows.items():
            for judge in row["judges"]:
                candidates[judge["model"]][key].append(judge)

    individual: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    for spec in ROTATIONS:
        model = spec["decider"]
        by_pair = candidates.get(model, {})
        if set(by_pair) != expected:
            raise ValueError(f"Could not recover a complete individual-grade source for {model}: {len(by_pair)}/{len(expected)} pairs")
        clean: dict[tuple[int, str], dict[str, Any]] = {}
        for key, entries in by_pair.items():
            grades = {entry["grade"] for entry in entries}
            if len(grades) != 1:
                raise ValueError(f"Inconsistent individual grades for {model} at {key}: {sorted(grades)}")
            chosen = entries[0]
            clean[key] = {"finalGrade": chosen["grade"], "judges": [chosen], "decider": None}
        individual[model] = clean
    return individual


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def sanitize_public_metadata(bundle: dict[str, Any]) -> None:
    """Keep public provenance neutral while preserving the two-source structure."""
    metadata = bundle.setdefault("metadata", {})
    metadata["projectId"] = "human_eval_v1"
    for source in metadata.get("combinedFrom", []):
        source["projectId"] = (
            "human_eval_v1_topup_v2"
            if source.get("projectId") == "human_eval_v1_topup_v2"
            else "human_eval_v1"
        )
        if "bundleFile" in source:
            suffix = "_topup_v2" if source["projectId"] == "human_eval_v1_topup_v2" else ""
            source["bundleFile"] = f"human_eval_v1{suffix}.json"
    metadata.pop("sampling", None)
    metadata["notes"] = [
        "This is a combined read-only snapshot of two independent human-evaluation runs, not a population-representative pooled sample.",
        "Sampling strata are retained only where needed to reproduce the published validation analysis.",
    ]
def main() -> None:
    args = parse_args()
    input_path, output_path = resolve(args.input), resolve(args.output)
    if output_path.suffix.lower() != ".json":
        raise ValueError("The public bundle output must use a .json extension.")
    if not input_path.exists():
        raise FileNotFoundError(f"Input bundle not found: {input_path}")
    if output_path.exists() and not args.overwrite and not args.dry_run:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")

    bundle = json.loads(input_path.read_text(encoding="utf-8"))
    if bundle.get("schema") != "trapqa-human-evaluation-v1":
        raise ValueError(f"Unexpected bundle schema: {bundle.get('schema')!r}")
    full_rows = bundle.get("fullRows")
    human_items = bundle.get("humanItems")
    if not isinstance(full_rows, list) or not isinstance(human_items, list):
        raise ValueError("Bundle must contain fullRows and humanItems arrays")
    expected = {pair_key(row.get("questionId"), row.get("model")) for row in full_rows}
    if len(expected) != len(full_rows):
        raise ValueError("Bundle fullRows contains duplicate ID/model pairs")

    rotations = {spec["run"]: read_rotation(spec) for spec in ROTATIONS}
    verify_pair_coverage(expected, rotations)
    individual = build_individual_sources(expected, rotations)

    configurations = []
    for spec in ROTATIONS:
        configurations.append({
            "key": config_key(spec, "individual"), "label": config_label(spec, "individual"),
            "kind": "individual", "costTier": spec["costTier"], "model": spec["decider"],
        })
        configurations.append({
            "key": config_key(spec, "fusion"), "label": config_label(spec, "fusion"),
            "kind": "juryFusion", "costTier": spec["costTier"], "model": spec["decider"], "run": spec["run"],
        })

    for row in full_rows:
        key = pair_key(row.get("questionId"), row.get("model"))
        grades: dict[str, str] = {}
        for spec in ROTATIONS:
            grades[config_key(spec, "individual")] = individual[spec["decider"]][key]["finalGrade"]
            grades[config_key(spec, "fusion")] = rotations[spec["run"]][key]["decider"]["grade"]
        row["evaluationGrades"] = grades

    for item in human_items:
        key = pair_key(item.get("questionId"), item.get("model"))
        if key not in expected:
            raise ValueError(f"Human item is absent from fullRows: {key}")
        sources: dict[str, dict[str, Any]] = {}
        for spec in ROTATIONS:
            sources[config_key(spec, "individual")] = individual[spec["decider"]][key]
            run_row = rotations[spec["run"]][key]
            sources[config_key(spec, "fusion")] = {
                "finalGrade": run_row["decider"]["grade"], "judges": run_row["judges"],
                "decider": run_row["decider"], "sourceRun": spec["run"],
            }
        item["sources"] = sources
        item["evaluationSources"] = sources
        item["sourceProjectId"] = "human_eval_v1"
        if "studyId" in item:
            item["studyId"] = "human_eval_v1"
        for field in RUBRIC_FIELDS:
            item.pop(field, None)

    bundle["evaluationConfigurationSchema"] = "trapqa-evaluator-configurations-v1"
    bundle["evaluationConfigurations"] = configurations
    sanitize_public_metadata(bundle)
    bundle["metadata"]["evaluationConfigurationData"] = {
        "description": "All eight individual evaluators and all eight rotated jury-fusion configurations.",
        "sourceRuns": [spec["run"] for spec in ROTATIONS],
    }

    print(f"Validated {len(full_rows):,} full response pairs and {len(human_items):,} human-graded responses.")
    print("Added 16 evaluator configurations (8 individual, 8 jury fusion).")
    print("Left out the rubrics (they stay in data/raw/TRAP-QA.xlsx).")
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    if args.dry_run:
        print("Dry run complete; no file was written.")
        return
    atomic_write_json(output_path, bundle)
    print("Wrote portable JSON bundle successfully.")


if __name__ == "__main__":
    main()
