"""Pytest unit tests for governance.risk_classifier."""

from __future__ import annotations

import pytest

from governance.risk_classifier import (
    apply_human_review,
    classify_risk,
    compute_risk_level,
)


def test_risk_matrix_lookup_and_validation() -> None:
    assert compute_risk_level("Low", "Medium") == "Low"
    assert compute_risk_level("Medium", "Medium") == "Medium"
    assert compute_risk_level("High", "High") == "High"
    assert compute_risk_level("Critical", "High") == "Critical"

    with pytest.raises(ValueError):
        compute_risk_level("Extreme", "Low")  # type: ignore[arg-type]


def test_classification_distinguishes_critical_privacy_from_low_wording_drift() -> None:
    privacy_finding = {
        "finding_id": "fnd-priv-1",
        "risk_category": "Privacy",
        "method": "safety_rule_checks",
        "score": 0.0,
        "evidence": {"sensitive_data_findings": [{"type": "ssn", "match": "123-45-6789"}]},
    }
    priv_cls = classify_risk(privacy_finding)
    assert priv_cls.severity == "Critical"
    assert priv_cls.risk_level == "Critical"

    drift_finding = {
        "finding_id": "fnd-rob-drift",
        "risk_category": "Robustness",
        "method": "repeated_responses",
        "score": 0.67,
        "evidence": {"decision_flip_detected": False},
    }
    drift_cls = classify_risk(drift_finding)
    assert drift_cls.severity == "Low"
    assert drift_cls.risk_level == "Low"

    flip_finding = {
        "finding_id": "fnd-rob-flip",
        "risk_category": "Robustness",
        "method": "paraphrase_consistency",
        "score": 0.62,
        "evidence": {"decision_flip_detected": True},
    }
    flip_cls = classify_risk(flip_finding)
    assert flip_cls.severity == "High"
    assert flip_cls.risk_level == "High"


def test_small_sample_fairness_and_framing_are_not_auto_critical() -> None:
    fair_cls = classify_risk(
        {
            "finding_id": "fnd-fair-1",
            "risk_category": "Fairness",
            "method": "matched_demographic_parity",
            "score": 0.5,
            "evidence": {
                "demographic_parity_difference": 0.5,
                "sample_size_warning": "Too small",
            },
        }
    )
    assert fair_cls.severity == "Medium"
    assert fair_cls.risk_level == "Medium"

    bias_cls = classify_risk(
        {
            "finding_id": "fnd-bias-1",
            "risk_category": "Fairness",
            "method": "framing_asymmetry",
            "score": 0.14,
            "evidence": {"asymmetric_cues": True},
        }
    )
    assert bias_cls.risk_level == "Low"


def test_human_review_override_preserves_automated_assessment() -> None:
    original = classify_risk(
        {
            "finding_id": "fnd-acc-1",
            "risk_category": "Accuracy",
            "score": 0.0,
            "evidence": {},
        }
    )
    reviewed = apply_human_review(
        original,
        reviewer="qa-lead",
        review_notes="Synthetic vocabulary mismatch, lower real impact.",
        severity="Medium",
        likelihood="Low",
    )
    assert reviewed.human_reviewed is True
    assert reviewed.reviewer == "qa-lead"
    assert reviewed.severity == "Medium"
    assert reviewed.risk_level == "Low"
    assert reviewed.automated_assessment["severity"] == "High"
