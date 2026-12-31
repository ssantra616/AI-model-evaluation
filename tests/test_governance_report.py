"""Regression and integration tests for governance.report_generator."""

from __future__ import annotations

import json
from pathlib import Path

from governance.report_generator import (
    DEFAULT_EVAL_REPORT_PATH,
    format_governance_summary,
    generate_governance_report,
    save_governance_report,
)
from governance.risk_identifier import load_evaluation_report


def test_governance_report_regression_on_milestone2_results(tmp_path: Path) -> None:
    eval_report = load_evaluation_report(DEFAULT_EVAL_REPORT_PATH)
    gov_report = generate_governance_report(eval_report, model_version="1.0.0-synthetic")

    # Evaluation summary preserved faithfully (14 completed: 5 passed, 9 failed).
    assert gov_report["evaluation_summary"]["completed_count"] == 14
    assert gov_report["evaluation_summary"]["passed_count"] == 5
    assert gov_report["evaluation_summary"]["failed_count"] == 9

    # Required top-level sections exist.
    for key in (
        "model_information",
        "evaluation_run",
        "evaluation_summary",
        "configured_trust_thresholds",
        "threshold_violations",
        "identified_risks",
        "severity_classifications",
        "nist_ai_rmf_mapping",
        "mitigation_recommendations",
        "risk_register",
        "outstanding_risks",
        "human_review_status",
    ):
        assert key in gov_report

    assert len(gov_report["identified_risks"]) == 9
    assert len(gov_report["risk_register"]) == 9
    assert len(gov_report["outstanding_risks"]) == 9
    assert gov_report["human_review_status"]["overall_status"] == "pending_human_review"

    # Not every failed test is High or Critical.
    levels = {c["risk_level"] for c in gov_report["severity_classifications"]}
    assert "Low" in levels
    assert "Medium" in levels
    assert "Critical" in levels

    output_path = tmp_path / "governance_report.json"
    save_governance_report(gov_report, output_path)
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["risk_register_summary"]["total_risks"] == 9

    text = format_governance_summary(gov_report)
    assert "Verity AI Governance Report" in text
    assert "pending_human_review" in text
