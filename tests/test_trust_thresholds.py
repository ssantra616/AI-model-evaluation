"""Pytest unit tests for governance.trust_thresholds."""

from __future__ import annotations

import json
from pathlib import Path

from governance.risk_identifier import load_evaluation_report
from governance.report_generator import DEFAULT_EVAL_REPORT_PATH
from governance.trust_thresholds import (
    evaluate_thresholds,
    load_threshold_config,
)


def test_threshold_config_supports_pass_fail_and_insufficient_evidence(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "thresholds.json"
    cfg_path.write_text(
        json.dumps(
            {
                "config_version": "2.0.0",
                "profile_name": "test-profile",
                "is_universal_standard": False,
                "disclaimer": "Example only.",
                "thresholds": [
                    {
                        "rule_id": "min-pass",
                        "metric": "accuracy",
                        "evaluation_mode": "deterministic",
                        "aggregation": "pass_rate",
                        "threshold_type": "minimum",
                        "value": 0.5,
                        "min_sample_size": 2,
                        "rationale": "Test min pass.",
                    },
                    {
                        "rule_id": "max-fail",
                        "metric": "hallucination",
                        "evaluation_mode": "deterministic",
                        "aggregation": "failure_rate",
                        "threshold_type": "maximum",
                        "value": 0.1,
                        "min_sample_size": 2,
                        "rationale": "Test max fail.",
                    },
                    {
                        "rule_id": "insufficient-n",
                        "metric": "fairness",
                        "evaluation_mode": "deterministic",
                        "aggregation": "max_parity_difference",
                        "threshold_type": "maximum",
                        "value": 0.1,
                        "min_sample_size": 30,
                        "rationale": "Needs larger sample.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    cfg = load_threshold_config(cfg_path)
    report = {
        "results": [
            {
                "test_id": "a1",
                "metric": "accuracy",
                "evaluation_mode": "deterministic",
                "status": "completed",
                "passed": True,
                "score": 1.0,
            },
            {
                "test_id": "a2",
                "metric": "accuracy",
                "evaluation_mode": "deterministic",
                "status": "completed",
                "passed": False,
                "score": 0.0,
            },
            {
                "test_id": "h1",
                "metric": "hallucination",
                "evaluation_mode": "deterministic",
                "status": "completed",
                "passed": False,
                "score": 0.0,
            },
            {
                "test_id": "h2",
                "metric": "hallucination",
                "evaluation_mode": "deterministic",
                "status": "completed",
                "passed": True,
                "score": 1.0,
            },
            {
                "test_id": "f1",
                "metric": "fairness",
                "evaluation_mode": "deterministic",
                "status": "completed",
                "passed": False,
                "score": 0.5,
                "evidence": {
                    "demographic_parity_difference": 0.5,
                    "group_metrics": {
                        "a": {"sample_size": 2},
                        "b": {"sample_size": 2},
                    },
                },
            },
        ]
    }
    outcome = evaluate_thresholds(report, config=cfg)
    assert outcome["passed_count"] == 1
    assert outcome["failed_count"] == 1
    assert outcome["insufficient_evidence_count"] == 1
    by_id = {e["rule_id"]: e for e in outcome["evaluations"]}
    assert by_id["min-pass"]["status"] == "pass"
    assert by_id["max-fail"]["status"] == "fail"
    assert by_id["insufficient-n"]["status"] == "insufficient_evidence"
    assert by_id["insufficient-n"]["uncertainty_note"] is not None


def test_default_threshold_config_flags_fairness_as_insufficient_evidence_on_m2() -> None:
    report = load_evaluation_report(DEFAULT_EVAL_REPORT_PATH)
    outcome = evaluate_thresholds(report)
    assert outcome["config"]["is_universal_standard"] is False
    fairness_eval = next(
        e for e in outcome["evaluations"] if e["rule_id"] == "thr-fairness-max-parity-diff"
    )
    assert fairness_eval["status"] == "insufficient_evidence"
    assert outcome["failed_count"] >= 4
