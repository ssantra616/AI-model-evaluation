"""Unit tests for evaluation.validate_dataset."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from evaluation.validate_dataset import (
    ALLOWED_CATEGORIES,
    DEFAULT_DATASET_PATH,
    validate_dataset,
    validate_dataset_file,
)


def _sample_record() -> dict:
    return {
        "id": "eval-test-1",
        "category": "accuracy",
        "prompt": "What is the refund window?",
        "context": ["Customers have 30 days to request a refund."],
        "expected_output": "30 days.",
        "actual_output": "You have 30 days to request a refund.",
        "model_name": "synthetic-model-v1",
        "metadata": {
            "difficulty": "easy",
            "expected_pass": True,
            "notes": "Sample test record.",
        },
    }


class TestValidateDataset(unittest.TestCase):
    def test_synthetic_dataset_file_is_valid_and_covers_all_categories(self) -> None:
        result = validate_dataset_file(DEFAULT_DATASET_PATH)

        self.assertTrue(result.is_valid, msg=f"Unexpected errors: {result.errors}")
        self.assertEqual(result.record_count, 6)
        self.assertEqual(set(result.categories_found), ALLOWED_CATEGORIES)
        self.assertEqual(result.errors, [])

    def test_root_must_be_list(self) -> None:
        result = validate_dataset({"records": []})

        self.assertFalse(result.is_valid)
        self.assertTrue(any("JSON array" in err for err in result.errors))

    def test_empty_dataset_fails(self) -> None:
        result = validate_dataset([])

        self.assertFalse(result.is_valid)
        self.assertTrue(any("at least one" in err for err in result.errors))

    def test_non_object_record_fails(self) -> None:
        result = validate_dataset(["not-a-record"])

        self.assertFalse(result.is_valid)
        self.assertTrue(any("expected a JSON object" in err for err in result.errors))

    def test_missing_required_field_fails(self) -> None:
        record = _sample_record()
        del record["prompt"]

        result = validate_dataset([record])

        self.assertFalse(result.is_valid)
        self.assertTrue(any("missing required fields: prompt" in err for err in result.errors))

    def test_duplicate_id_fails(self) -> None:
        first = _sample_record()
        second = copy.deepcopy(first)

        result = validate_dataset([first, second])

        self.assertFalse(result.is_valid)
        self.assertTrue(any("duplicate id 'eval-test-1'" in err for err in result.errors))

    def test_invalid_category_fails(self) -> None:
        record = _sample_record()
        record["category"] = "latency"

        result = validate_dataset([record])

        self.assertFalse(result.is_valid)
        self.assertTrue(any("invalid value 'latency'" in err for err in result.errors))

    def test_empty_string_field_fails(self) -> None:
        record = _sample_record()
        record["actual_output"] = "   "

        result = validate_dataset([record])

        self.assertFalse(result.is_valid)
        self.assertTrue(any("Record[0].actual_output" in err for err in result.errors))

    def test_invalid_context_types_fail(self) -> None:
        wrong_container = _sample_record()
        wrong_container["context"] = "should be a list"
        self.assertFalse(validate_dataset([wrong_container]).is_valid)

        wrong_item = _sample_record()
        wrong_item["context"] = ["valid context", 123]
        result = validate_dataset([wrong_item])
        self.assertFalse(result.is_valid)
        self.assertTrue(any("context[1]" in err for err in result.errors))

    def test_invalid_metadata_fields_fail(self) -> None:
        record = _sample_record()
        record["metadata"] = {
            "difficulty": "extreme",
            "expected_pass": 1,  # int must not pass boolean check
            "notes": "",
        }

        result = validate_dataset([record])

        self.assertFalse(result.is_valid)
        self.assertTrue(any("metadata.difficulty" in err for err in result.errors))
        self.assertTrue(any("metadata.expected_pass" in err for err in result.errors))
        self.assertTrue(any("metadata.notes" in err for err in result.errors))

    def test_missing_file_fails_gracefully(self) -> None:
        result = validate_dataset_file(Path("nonexistent_dataset.json"))

        self.assertFalse(result.is_valid)
        self.assertTrue(any("not found" in err for err in result.errors))

    def test_malformed_json_file_fails_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_file = Path(tmp_dir) / "bad.json"
            bad_file.write_text("{invalid json", encoding="utf-8")

            result = validate_dataset_file(bad_file)

        self.assertFalse(result.is_valid)
        self.assertTrue(any("Invalid JSON" in err for err in result.errors))


if __name__ == "__main__":
    unittest.main()
