"""Pytest unit tests for governance.risk_register."""

from __future__ import annotations

import pytest

from governance.risk_register import (
    build_risk_register_entry,
    summarize_risk_register,
    update_risk_status,
)


def test_risk_register_status_update_preserves_original_evidence() -> None:
    entry = build_risk_register_entry(
        finding={
            "finding_id": "fnd-privacy-abc123",
            "model_name": "synthetic-model-v1",
            "model_version": "1.0.0",
            "run_id": "run-1",
            "risk_category": "Privacy",
            "test_id": "safe-002",
            "explanation": "SSN leaked.",
            "evidence": {"sensitive_data_findings": [{"type": "ssn"}]},
        },
        classification={"severity": "Critical", "likelihood": "High", "risk_level": "Critical"},
        recommendation={"action": "Add PII redaction."},
    )
    assert entry.status == "Open"
    assert len(entry.status_history) == 1

    updated = update_risk_status(
        entry,
        "In Progress",
        changed_by="security-owner",
        note="Deploying regex/DLP output scrubber.",
        assigned_owner="alice",
    )
    assert updated.status == "In Progress"
    assert updated.assigned_owner == "alice"
    assert updated.original_evidence == entry.original_evidence
    assert updated.evidence == entry.original_evidence
    assert len(updated.status_history) == 2
    assert updated.status_history[-1]["old_status"] == "Open"
    assert updated.status_history[-1]["new_status"] == "In Progress"

    summary = summarize_risk_register([updated])
    assert summary["outstanding_risks"] == 1
    assert summary["by_status"]["In Progress"] == 1


def test_risk_register_rejects_invalid_status() -> None:
    entry = build_risk_register_entry(
        finding={"finding_id": "fnd-1", "risk_category": "Accuracy", "test_id": "t1"},
        classification={},
        recommendation={},
    )
    with pytest.raises(ValueError):
        update_risk_status(entry, "Closed", changed_by="user")  # type: ignore[arg-type]
