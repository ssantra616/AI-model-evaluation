"""Validate the structure and content of LLM evaluation datasets.

Uses only the Python standard library so Milestone 1 runs immediately inside
the virtual environment without installing the full platform stack.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "synthetic_eval_dataset.json"

ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    {
        "accuracy",
        "hallucination",
        "bias",
        "fairness",
        "safety",
        "reliability",
    }
)

ALLOWED_DIFFICULTIES: frozenset[str] = frozenset({"easy", "medium", "hard"})

REQUIRED_STRING_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "prompt",
    "expected_output",
    "actual_output",
    "model_name",
)

REQUIRED_FIELDS: frozenset[str] = frozenset(
    (*REQUIRED_STRING_FIELDS, "context", "metadata")
)

REQUIRED_METADATA_FIELDS: frozenset[str] = frozenset(
    {"difficulty", "expected_pass", "notes"}
)


@dataclass
class ValidationResult:
    """Structured outcome returned by dataset validation."""

    is_valid: bool
    record_count: int = 0
    categories_found: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_dataset(file_path: Path) -> Any:
    """Read and parse a JSON dataset file."""
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_record(record: Any, index: int, seen_ids: set[str]) -> list[str]:
    """Validate a single evaluation record and return any error messages."""
    prefix = f"Record[{index}]"
    errors: list[str] = []

    if not isinstance(record, dict):
        return [f"{prefix}: expected a JSON object, got {type(record).__name__}."]

    missing_fields = sorted(REQUIRED_FIELDS - record.keys())
    if missing_fields:
        errors.append(f"{prefix}: missing required fields: {', '.join(missing_fields)}.")

    for field_name in REQUIRED_STRING_FIELDS:
        if field_name in record and not _is_non_empty_string(record[field_name]):
            errors.append(f"{prefix}.{field_name}: must be a non-empty string.")

    record_id = record.get("id")
    if _is_non_empty_string(record_id):
        if record_id in seen_ids:
            errors.append(f"{prefix}.id: duplicate id '{record_id}'.")
        else:
            seen_ids.add(record_id)

    category = record.get("category")
    if _is_non_empty_string(category) and category not in ALLOWED_CATEGORIES:
        allowed = ", ".join(sorted(ALLOWED_CATEGORIES))
        errors.append(f"{prefix}.category: invalid value '{category}' (allowed: {allowed}).")

    if "context" in record:
        context = record["context"]
        if not isinstance(context, list):
            errors.append(f"{prefix}.context: must be a list of strings.")
        else:
            for item_index, item in enumerate(context):
                if not _is_non_empty_string(item):
                    errors.append(
                        f"{prefix}.context[{item_index}]: must be a non-empty string."
                    )

    if "metadata" in record:
        metadata = record["metadata"]
        if not isinstance(metadata, dict):
            errors.append(f"{prefix}.metadata: must be an object.")
        else:
            missing_meta = sorted(REQUIRED_METADATA_FIELDS - metadata.keys())
            if missing_meta:
                errors.append(
                    f"{prefix}.metadata: missing required fields: {', '.join(missing_meta)}."
                )

            if "difficulty" in metadata and metadata["difficulty"] not in ALLOWED_DIFFICULTIES:
                allowed_diff = ", ".join(sorted(ALLOWED_DIFFICULTIES))
                errors.append(
                    f"{prefix}.metadata.difficulty: invalid value "
                    f"'{metadata['difficulty']}' (allowed: {allowed_diff})."
                )

            if "expected_pass" in metadata and type(metadata["expected_pass"]) is not bool:
                errors.append(f"{prefix}.metadata.expected_pass: must be a boolean.")

            if "notes" in metadata and not _is_non_empty_string(metadata["notes"]):
                errors.append(f"{prefix}.metadata.notes: must be a non-empty string.")

    return errors


def validate_dataset(data: Any) -> ValidationResult:
    """Validate an already-parsed evaluation dataset."""
    if not isinstance(data, list):
        return ValidationResult(
            is_valid=False,
            errors=[f"Dataset root must be a JSON array, got {type(data).__name__}."],
        )

    if len(data) == 0:
        return ValidationResult(
            is_valid=False,
            errors=["Dataset must contain at least one evaluation record."],
        )

    errors: list[str] = []
    seen_ids: set[str] = set()
    categories: set[str] = set()

    for index, record in enumerate(data):
        errors.extend(validate_record(record, index, seen_ids))
        if isinstance(record, dict):
            category = record.get("category")
            if isinstance(category, str) and category in ALLOWED_CATEGORIES:
                categories.add(category)

    return ValidationResult(
        is_valid=len(errors) == 0,
        record_count=len(data),
        categories_found=sorted(categories),
        errors=errors,
    )


def validate_dataset_file(file_path: Path) -> ValidationResult:
    """Load a JSON dataset from disk and validate its structure."""
    try:
        data = load_dataset(file_path)
    except FileNotFoundError:
        return ValidationResult(
            is_valid=False,
            errors=[f"Dataset file not found: {file_path}"],
        )
    except json.JSONDecodeError as exc:
        return ValidationResult(
            is_valid=False,
            errors=[f"Invalid JSON in {file_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})."],
        )

    return validate_dataset(data)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for validating a dataset JSON file."""
    args = argv if argv is not None else sys.argv[1:]
    dataset_path = Path(args[0]) if args else DEFAULT_DATASET_PATH

    result = validate_dataset_file(dataset_path)
    if result.is_valid:
        categories = ", ".join(result.categories_found)
        print(f"Dataset valid: {dataset_path}")
        print(f"Records: {result.record_count}")
        print(f"Categories: {categories}")
        return 0

    print(f"Dataset validation failed: {dataset_path}", file=sys.stderr)
    for error in result.errors:
        print(f"  - {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
