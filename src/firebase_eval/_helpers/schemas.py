from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

CANONICAL_CATEGORIES = [
    "Perspective & Contextual Blindness",
    "Temporal Common Sense",
    "Social & Behavioral Common Sense",
    "Physical & Spatial Common Sense",
    "Linguistic Misdirection & Wordplay",
    "Logical Common Sense",
]

CATEGORY_ALIASES = {
    "perspective & contextual blindness": "Perspective & Contextual Blindness",
    "temporal common sense": "Temporal Common Sense",
    "social & behavioral common sense": "Social & Behavioral Common Sense",
    "social & behavioural common sense": "Social & Behavioral Common Sense",
    "social common sense": "Social & Behavioral Common Sense",
    "physical & spatial common sense": "Physical & Spatial Common Sense",
    "physical common sense": "Physical & Spatial Common Sense",
    "spatio-temporal relation": "Physical & Spatial Common Sense",
    "linguistic misdirection & wordplay": "Linguistic Misdirection & Wordplay",
    "semantic common sense": "Linguistic Misdirection & Wordplay",
    "logical common sense": "Logical Common Sense",
}

REQUIRED_GRADED_COLUMNS = {"ID", "Model", "Response"}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return repo_root() / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_category(category: object) -> str:
    clean = re.sub(r"\s+", " ", str(category or "").strip())
    if not clean or clean.lower() == "nan":
        return "Uncategorized"
    return CATEGORY_ALIASES.get(clean.lower(), clean)


def response_item_id(question_id: int | str, model: str) -> str:
    model_key = re.sub(r"[^A-Za-z0-9]+", "_", str(model).strip()).strip("_").lower()
    return f"q{int(question_id)}__{model_key}"


def code_label(prefix: str, index: int) -> str:
    return f"{prefix}_{index:02d}"


def ensure_unique(values: Iterable[object], label: str) -> None:
    seen = set()
    duplicates = []
    for value in values:
        if value in seen:
            duplicates.append(value)
        seen.add(value)
    if duplicates:
        sample = ", ".join(map(str, duplicates[:10]))
        raise ValueError(f"Duplicate {label}: {sample}")
