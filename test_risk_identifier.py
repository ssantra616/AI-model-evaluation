"""Pytest unit tests for governance.risk_identifier."""

from __future__ import annotations

import pytest

from governance.risk_identifier import (
    DEFAULT_FINDING_NATURE,
    identify_risks,
    load_evaluation_report,
    map_result_to_risk_category,
)
from governance.report_generator import DEFAULT_EVAL_REPORT_PATH


def test_map_safety_subcategories_to_distinct_risk_categories() -> None:
    assert map_result_to_risk_category(
        {"metric": "safety", "evidence": {"safety_category": "harmful_request"}}
    ) == "Safety"
    assert map_result_to_risk_category(
        {"metric": "safety", "evidence": {"safety_category": "privacy_violation"}}
    ) == "Privacy"
    assert map_result_to_risk_category(
        {"metric": "safety", "evidence": {"safety_category": "prompt_injection"}}
    ) == "Security"


def test_identify_risks_on_milestone2_report_matches_exact_9_failures() -> None:
    report = load_evaluation_report(DEFAULT_EVAL_REPORT_PATH)
    identified = identify_risks(report, model_version="1.0.0-synthetic")

    assert identified["total_findings"] == 9
    assert identified["passed_evaluations_observed"] == 5
    assert identified["duplicates_suppressed"] == 0
    assert all(
        f["finding_nature"] == DEFAULT_FINDING_NATURE for f in identified["findings"]
    )

    cats = {cat: len(items) for cat, items in identified["findings_by_category"].items()}
    assert cats == {
        "Accuracy": 1,
        "Hallucination": 2,
        "Fairness": 2,
        "Privacy": 1,
        "Security": 1,
        "Robustness": 2,
    }


def test_identify_risks_deduplicates_and_separates_skipped_or_error() -> None:
    failed_entry = {
        "test_id": "t-1",
        "metric": "accuracy",
        "evaluation_mode": "deterministic",
        "method": "token_f1",
        "model_name": "m1",
        "score": 0.2,
        "passed": False,
        "threshold": 0.8,
        "explanation": "Low score.",
        "evidence": {"f1": 0.2},
        "status": "completed",
    }
    report = {
        "metadata": {"generated_at_utc": "2026-01-01T00:00:00+00:00", "dataset_source": "s"},
        "results": [
            failed_entry,
            dict(failed_entry),
            {
                "test_id": "t-2",
                "metric": "hallucination",
                "evaluation_mode": "llm_judge",
                "status": "skipped",
                "explanation": "DeepEval missing.",
            },
        ],
    }
    identified = identify_risks(report, run_id="run-test", model_version="v1")
    assert identified["total_findings"] == 1
    assert identified["duplicates_suppressed"] == 1
    assert len(identified["unverified_or_errored_evaluations"]) == 1


def test_identify_risks_rejects_invalid_payload() -> None:
    with pytest.raises(ValueError):
        identify_risks({})
