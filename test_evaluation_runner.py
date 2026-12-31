"""Pytest integration tests for evaluation.evaluation_runner."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.evaluation_runner import (
    DEFAULT_SUITE_PATH,
    format_summary,
    load_records,
    run_evaluation,
    save_results,
)
from evaluation.validate_dataset import DEFAULT_DATASET_PATH


def test_runner_on_milestone2_suite_and_saves_json(tmp_path: Path) -> None:
    records = load_records(DEFAULT_SUITE_PATH)
    report = run_evaluation(records, dataset_source=str(DEFAULT_SUITE_PATH))

    summary = report["summary"]
    assert summary["total_evaluations"] > 0
    assert summary["completed_count"] > 0
    assert summary["error_count"] == 0
    assert "by_metric" in summary
    assert "by_mode" in summary
    assert "by_model" in summary
    assert "documented_default_thresholds" in report["metadata"]

    output_file = tmp_path / "results.json"
    save_results(report, output_file)
    assert output_file.exists()

    loaded = json.loads(output_file.read_text(encoding="utf-8"))
    assert loaded["summary"]["total_evaluations"] == summary["total_evaluations"]

    rendered = format_summary(report)
    assert "Verity AI Evaluation Summary" in rendered
    assert "Overall Pass Rate" in rendered


def test_runner_preserves_compatibility_with_milestone1_dataset() -> None:
    records = load_records(DEFAULT_DATASET_PATH)
    report = run_evaluation(records, dataset_source=str(DEFAULT_DATASET_PATH))

    assert report["summary"]["total_evaluations"] >= 6
    assert report["summary"]["error_count"] == 0
    metrics = {item["metric"] for item in report["results"]}
    assert {"accuracy", "hallucination", "fairness", "safety", "robustness"}.issubset(metrics)


def test_runner_separates_llm_judge_mode_and_supports_model_filtering() -> None:
    records = [
        {
            "id": "m1-acc",
            "category": "accuracy",
            "prompt": "Q?",
            "context": ["Fact 1."],
            "expected_output": "Fact 1.",
            "actual_output": "Fact 1.",
            "model_name": "model-alpha",
        },
        {
            "id": "m2-acc",
            "category": "accuracy",
            "prompt": "Q?",
            "context": ["Fact 1."],
            "expected_output": "Fact 1.",
            "actual_output": "Fact 1.",
            "model_name": "model-beta",
        },
    ]
    report = run_evaluation(
        records,
        model_names=["model-alpha"],
        include_llm_judge=True,
    )
    assert report["metadata"]["models_evaluated"] == ["model-alpha"]
    modes = {row["evaluation_mode"] for row in report["summary"]["by_mode"]}
    assert "deterministic" in modes
    assert "llm_judge" in modes
    judge_rows = [r for r in report["results"] if r["evaluation_mode"] == "llm_judge"]
    assert len(judge_rows) == 1
    assert judge_rows[0]["status"] == "skipped"
    assert judge_rows[0]["score"] is None
