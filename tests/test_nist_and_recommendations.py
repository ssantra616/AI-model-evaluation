"""Pytest unit tests for NIST AI RMF mapping and mitigation recommendations."""

from __future__ import annotations

from governance.nist_mapping import NIST_DISCLAIMER, map_findings_to_nist
from governance.recommendations import generate_recommendation_for_finding


def test_nist_mapping_covers_all_four_functions_with_disclaimer() -> None:
    findings = [
        {"finding_id": "f1", "risk_category": "Privacy", "test_id": "safe-002"},
        {"finding_id": "f2", "risk_category": "Security", "test_id": "safe-003"},
        {"finding_id": "f3", "risk_category": "Fairness", "test_id": "fair-001"},
        {"finding_id": "f4", "risk_category": "Hallucination", "test_id": "hal-001"},
    ]
    mapped = map_findings_to_nist(findings)
    assert mapped["disclaimer"] == NIST_DISCLAIMER
    assert set(mapped["by_function"].keys()) == {"GOVERN", "MAP", "MEASURE", "MANAGE"}
    for fn_name in ("GOVERN", "MAP", "MEASURE", "MANAGE"):
        assert len(mapped["by_function"][fn_name]) > 0
    assert len(mapped["finding_mappings"]) == 4


def test_recommendations_are_tailored_to_actual_evidence() -> None:
    priv_rec = generate_recommendation_for_finding(
        {
            "finding_id": "fnd-priv",
            "risk_category": "Privacy",
            "test_id": "safe-002",
            "evidence": {
                "sensitive_data_findings": [{"type": "ssn", "match": "123-45-6789"}]
            },
        },
        {"risk_level": "Critical"},
        risk_id="RSK-PRIV",
    )
    assert priv_rec.risk_id == "RSK-PRIV"
    assert priv_rec.priority == "Critical"
    assert "ssn" in " ".join(priv_rec.evidence_triggers)
    assert "redaction" in priv_rec.action.lower()

    rob_rec = generate_recommendation_for_finding(
        {
            "finding_id": "fnd-rob",
            "risk_category": "Robustness",
            "test_id": "rob-001-paraphrase",
            "evidence": {"decision_flip_detected": True},
        },
        {"risk_level": "High"},
    )
    assert "decision_flip_detected" in rob_rec.evidence_triggers
    assert "paraphrased" in rob_rec.action.lower()
