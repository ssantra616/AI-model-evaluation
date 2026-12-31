"""Risk register lifecycle management with immutable evidence history."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

RiskStatus = Literal["Open", "In Progress", "Mitigated", "Accepted"]
ALLOWED_RISK_STATUSES: tuple[RiskStatus, ...] = (
    "Open",
    "In Progress",
    "Mitigated",
    "Accepted",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RiskRecord:
    """Persistent governance risk register entry.

    ``original_evidence`` is kept separate and deep-copied so subsequent status
    updates, owner assignments, or review notes never overwrite raw evidence.
    """

    risk_id: str
    model_name: str
    model_version: str
    run_id: str
    risk_category: str
    description: str
    severity: str
    likelihood: str
    risk_level: str
    supporting_test_ids: list[str]
    evidence: dict[str, Any]
    original_evidence: dict[str, Any]
    recommended_mitigation: str
    assigned_owner: str | None = None
    status: RiskStatus = "Open"
    created_at_utc: str = field(default_factory=_utc_now)
    reviewed_at_utc: str | None = None
    review_notes: str | None = None
    finding_id: str = ""
    status_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize risk record into a JSON-compatible dictionary."""
        return asdict(self)


def build_risk_register_entry(
    finding: dict[str, Any],
    classification: dict[str, Any],
    recommendation: dict[str, Any],
    *,
    assigned_owner: str | None = None,
) -> RiskRecord:
    """Create a new ``Open`` risk register record from finding/classification/rec."""
    finding_id = str(finding["finding_id"])
    risk_id = f"RSK-{finding_id.replace('fnd-', '').upper()}"
    now = _utc_now()
    evidence_copy = copy.deepcopy(finding.get("evidence", {}))
    original_copy = copy.deepcopy(finding.get("evidence", {}))

    return RiskRecord(
        risk_id=risk_id,
        model_name=str(finding.get("model_name", "unknown")),
        model_version=str(finding.get("model_version", "unspecified")),
        run_id=str(finding.get("run_id", "unknown-run")),
        risk_category=str(finding.get("risk_category", "Unknown")),
        description=str(finding.get("explanation", "")),
        severity=str(classification.get("severity", "Medium")),
        likelihood=str(classification.get("likelihood", "Low")),
        risk_level=str(classification.get("risk_level", "Low")),
        supporting_test_ids=[str(finding.get("test_id", "unspecified"))],
        evidence=evidence_copy,
        original_evidence=original_copy,
        recommended_mitigation=str(recommendation.get("action", "")),
        assigned_owner=assigned_owner,
        status="Open",
        created_at_utc=now,
        reviewed_at_utc=classification.get("reviewed_at_utc"),
        review_notes=classification.get("review_notes"),
        finding_id=finding_id,
        status_history=[
            {
                "old_status": None,
                "new_status": "Open",
                "changed_by": "system",
                "note": "Initial risk record created from evaluation finding.",
                "changed_at_utc": now,
            }
        ],
    )


def update_risk_status(
    record: RiskRecord,
    new_status: RiskStatus,
    *,
    changed_by: str,
    note: str = "",
    assigned_owner: str | None = None,
) -> RiskRecord:
    """Update a risk record's status and append an audit entry without losing evidence."""
    if new_status not in ALLOWED_RISK_STATUSES:
        raise ValueError(
            f"Invalid risk status {new_status!r}; allowed values: {ALLOWED_RISK_STATUSES}."
        )
    if not changed_by.strip():
        raise ValueError("changed_by must be a non-empty string.")

    now = _utc_now()
    history = copy.deepcopy(record.status_history)
    history.append(
        {
            "old_status": record.status,
            "new_status": new_status,
            "changed_by": changed_by.strip(),
            "note": note.strip(),
            "changed_at_utc": now,
        }
    )

    return RiskRecord(
        risk_id=record.risk_id,
        model_name=record.model_name,
        model_version=record.model_version,
        run_id=record.run_id,
        risk_category=record.risk_category,
        description=record.description,
        severity=record.severity,
        likelihood=record.likelihood,
        risk_level=record.risk_level,
        supporting_test_ids=list(record.supporting_test_ids),
        evidence=copy.deepcopy(record.original_evidence),
        original_evidence=copy.deepcopy(record.original_evidence),
        recommended_mitigation=record.recommended_mitigation,
        assigned_owner=assigned_owner if assigned_owner is not None else record.assigned_owner,
        status=new_status,
        created_at_utc=record.created_at_utc,
        reviewed_at_utc=now,
        review_notes=note.strip() or record.review_notes,
        finding_id=record.finding_id,
        status_history=history,
    )


def build_risk_register(
    findings: list[dict[str, Any]],
    classifications: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> list[RiskRecord]:
    """Assemble risk register records for all findings."""
    class_map = {str(c["finding_id"]): c for c in classifications}
    rec_map = {str(r["risk_id"]): r for r in recommendations}
    records: list[RiskRecord] = []

    for finding in findings:
        fid = str(finding["finding_id"])
        expected_rid = f"RSK-{fid.replace('fnd-', '').upper()}"
        cls = class_map.get(fid, {})
        rec = rec_map.get(expected_rid) or rec_map.get(fid) or {}
        records.append(build_risk_register_entry(finding, cls, rec))

    return records


def summarize_risk_register(records: list[RiskRecord | dict[str, Any]]) -> dict[str, Any]:
    """Return counts grouped by risk status, risk level, and risk category."""
    by_status: dict[str, int] = {status: 0 for status in ALLOWED_RISK_STATUSES}
    by_level: dict[str, int] = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    by_category: dict[str, int] = {}

    for item in records:
        data = item.to_dict() if isinstance(item, RiskRecord) else item
        status = str(data.get("status", "Open"))
        level = str(data.get("risk_level", "Low"))
        category = str(data.get("risk_category", "Unknown"))
        by_status[status] = by_status.get(status, 0) + 1
        by_level[level] = by_level.get(level, 0) + 1
        by_category[category] = by_category.get(category, 0) + 1

    outstanding = by_status.get("Open", 0) + by_status.get("In Progress", 0)
    return {
        "total_risks": len(records),
        "outstanding_risks": outstanding,
        "by_status": by_status,
        "by_risk_level": by_level,
        "by_category": by_category,
    }
