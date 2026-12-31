"""Repository functions for persisting Verity AI runs, risks, and audit logs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.db import DEFAULT_DB_PATH, get_connection, init_db
from governance.risk_register import ALLOWED_RISK_STATUSES


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class GovernanceRepository:
    """SQLite repository using parameterized SQL and immutable audit trails."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        init_db(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return get_connection(self.db_path)

    def save_evaluation_run(
        self,
        *,
        run_id: str,
        report: dict[str, Any],
        model_version: str = "unspecified",
    ) -> None:
        """Persist an evaluation run and all of its individual evaluation results."""
        metadata = report.get("metadata", {})
        summary = report.get("summary", {})
        results = report.get("results", [])
        models = metadata.get("models_evaluated", ["unknown"])
        primary_model = str(models[0]) if models else "unknown"
        now = _utc_now()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, platform, dataset_source, model_name, model_version,
                    generated_at_utc, include_llm_judge, summary_json, metadata_json,
                    created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    summary_json = excluded.summary_json,
                    metadata_json = excluded.metadata_json,
                    model_version = excluded.model_version
                """,
                (
                    run_id,
                    str(metadata.get("platform", "Verity AI")),
                    str(metadata.get("dataset_source", "unknown")),
                    primary_model,
                    model_version,
                    str(metadata.get("generated_at_utc", now)),
                    1 if metadata.get("include_llm_judge") else 0,
                    json.dumps(summary),
                    json.dumps(metadata),
                    now,
                ),
            )
            conn.execute("DELETE FROM evaluation_results WHERE run_id = ?", (run_id,))
            for item in results:
                if not isinstance(item, dict):
                    continue
                passed_val = item.get("passed")
                conn.execute(
                    """
                    INSERT INTO evaluation_results (
                        run_id, test_id, metric, evaluation_mode, method,
                        model_name, score, passed, threshold, status,
                        explanation, evidence_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        str(item.get("test_id", "unspecified")),
                        str(item.get("metric", "unknown")),
                        str(item.get("evaluation_mode", "deterministic")),
                        str(item.get("method", "")),
                        str(item.get("model_name", primary_model)),
                        item.get("score"),
                        None if passed_val is None else (1 if passed_val else 0),
                        item.get("threshold"),
                        str(item.get("status", "unknown")),
                        str(item.get("explanation", "")),
                        json.dumps(item.get("evidence", {})),
                    ),
                )
            conn.commit()

    def save_threshold_config(self, config_dict: dict[str, Any]) -> None:
        """Persist a versioned trust threshold configuration."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trust_threshold_configs (
                    config_version, profile_name, is_universal_standard,
                    disclaimer, config_json, saved_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_name, config_version) DO UPDATE SET
                    disclaimer = excluded.disclaimer,
                    config_json = excluded.config_json,
                    saved_at_utc = excluded.saved_at_utc
                """,
                (
                    str(config_dict.get("config_version", "unspecified")),
                    str(config_dict.get("profile_name", "custom")),
                    1 if config_dict.get("is_universal_standard") else 0,
                    str(config_dict.get("disclaimer", "")),
                    json.dumps(config_dict),
                    now,
                ),
            )
            conn.commit()

    def save_risk_finding(
        self,
        risk_record: dict[str, Any],
        classification: dict[str, Any] | None = None,
    ) -> None:
        """Insert a risk register entry without overwriting original evidence on replay."""
        cls = classification or {}
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT risk_id FROM risk_findings WHERE risk_id = ?",
                (str(risk_record["risk_id"]),),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO risk_findings (
                        risk_id, finding_id, run_id, model_name, model_version,
                        risk_category, description, severity, likelihood, risk_level,
                        supporting_test_ids_json, evidence_json, original_evidence_json,
                        recommended_mitigation, assigned_owner, status,
                        human_reviewed, reviewer, review_notes,
                        automated_assessment_json, created_at_utc, reviewed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(risk_record["risk_id"]),
                        str(risk_record.get("finding_id", "")),
                        str(risk_record["run_id"]),
                        str(risk_record.get("model_name", "unknown")),
                        str(risk_record.get("model_version", "unspecified")),
                        str(risk_record.get("risk_category", "Unknown")),
                        str(risk_record.get("description", "")),
                        str(risk_record.get("severity", "Medium")),
                        str(risk_record.get("likelihood", "Low")),
                        str(risk_record.get("risk_level", "Low")),
                        json.dumps(risk_record.get("supporting_test_ids", [])),
                        json.dumps(risk_record.get("evidence", {})),
                        json.dumps(
                            risk_record.get("original_evidence", risk_record.get("evidence", {}))
                        ),
                        str(risk_record.get("recommended_mitigation", "")),
                        risk_record.get("assigned_owner"),
                        str(risk_record.get("status", "Open")),
                        1 if cls.get("human_reviewed") else 0,
                        cls.get("reviewer"),
                        risk_record.get("review_notes") or cls.get("review_notes"),
                        json.dumps(cls.get("automated_assessment", {})),
                        str(risk_record.get("created_at_utc", now)),
                        risk_record.get("reviewed_at_utc"),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO risk_status_history (
                        risk_id, old_status, new_status, changed_by, note, changed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(risk_record["risk_id"]),
                        None,
                        str(risk_record.get("status", "Open")),
                        "system",
                        "Initial risk record persisted from evaluation run.",
                        str(risk_record.get("created_at_utc", now)),
                    ),
                )
            conn.commit()

    def save_recommendation(self, recommendation: dict[str, Any]) -> None:
        """Persist a mitigation recommendation linked to its risk record."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mitigation_recommendations (
                    recommendation_id, risk_id, risk_category, priority,
                    action, rationale, verification_step,
                    supporting_test_ids_json, evidence_triggers_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(recommendation_id) DO UPDATE SET
                    priority = excluded.priority,
                    action = excluded.action,
                    rationale = excluded.rationale,
                    verification_step = excluded.verification_step
                """,
                (
                    str(recommendation["recommendation_id"]),
                    str(recommendation["risk_id"]),
                    str(recommendation.get("risk_category", "Unknown")),
                    str(recommendation.get("priority", "Medium")),
                    str(recommendation.get("action", "")),
                    str(recommendation.get("rationale", "")),
                    str(recommendation.get("verification_step", "")),
                    json.dumps(recommendation.get("supporting_test_ids", [])),
                    json.dumps(recommendation.get("evidence_triggers", [])),
                    now,
                ),
            )
            conn.commit()

    def update_risk_status(
        self,
        risk_id: str,
        new_status: str,
        *,
        changed_by: str,
        note: str = "",
        assigned_owner: str | None = None,
    ) -> None:
        """Update risk status and append an audit event without modifying original evidence."""
        if new_status not in ALLOWED_RISK_STATUSES:
            raise ValueError(
                f"Invalid status {new_status!r}; allowed values: {ALLOWED_RISK_STATUSES}."
            )
        if not changed_by.strip():
            raise ValueError("changed_by must be a non-empty string.")

        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status, assigned_owner FROM risk_findings WHERE risk_id = ?",
                (risk_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Risk record not found: {risk_id}")

            old_status = str(row["status"])
            owner = assigned_owner if assigned_owner is not None else row["assigned_owner"]
            conn.execute(
                """
                UPDATE risk_findings
                SET status = ?, assigned_owner = ?, review_notes = ?, reviewed_at_utc = ?
                WHERE risk_id = ?
                """,
                (new_status, owner, note.strip() or None, now, risk_id),
            )
            conn.execute(
                """
                INSERT INTO risk_status_history (
                    risk_id, old_status, new_status, changed_by, note, changed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (risk_id, old_status, new_status, changed_by.strip(), note.strip(), now),
            )
            conn.commit()

    def save_governance_report(
        self,
        governance_report: dict[str, Any],
        evaluation_report: dict[str, Any],
    ) -> None:
        """Persist an entire governance run transactionally in SQLite."""
        run_info = governance_report["evaluation_run"]
        model_info = governance_report["model_information"]
        self.save_evaluation_run(
            run_id=str(run_info["run_id"]),
            report=evaluation_report,
            model_version=str(model_info.get("model_version", "unspecified")),
        )
        self.save_threshold_config(governance_report["configured_trust_thresholds"])

        cls_by_finding = {
            str(item["finding_id"]): item
            for item in governance_report.get("severity_classifications", [])
            if isinstance(item, dict)
        }
        for risk in governance_report.get("risk_register", []):
            self.save_risk_finding(risk, cls_by_finding.get(str(risk.get("finding_id"))))

        for rec in governance_report.get("mitigation_recommendations", []):
            self.save_recommendation(rec)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch an evaluation run by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["summary"] = json.loads(result.pop("summary_json"))
            result["metadata"] = json.loads(result.pop("metadata_json"))
            result["include_llm_judge"] = bool(result["include_llm_judge"])
            return result

    def list_runs(self) -> list[dict[str, Any]]:
        """Return all persisted evaluation runs ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_runs ORDER BY generated_at_utc DESC, created_at_utc DESC"
            ).fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                entry = dict(row)
                entry["summary"] = json.loads(entry.pop("summary_json"))
                entry["metadata"] = json.loads(entry.pop("metadata_json"))
                entry["include_llm_judge"] = bool(entry["include_llm_judge"])
                output.append(entry)
            return output

    def get_all_evaluation_results(self) -> list[dict[str, Any]]:
        """Return all persisted evaluation results across all runs."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_results ORDER BY id"
            ).fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                entry = dict(row)
                entry["evidence"] = json.loads(entry.pop("evidence_json"))
                entry["passed"] = (
                    None if entry["passed"] is None else bool(entry["passed"])
                )
                output.append(entry)
            return output

    def get_evaluation_results(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch all evaluation results stored for a run."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_results WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                entry = dict(row)
                entry["evidence"] = json.loads(entry.pop("evidence_json"))
                entry["passed"] = (
                    None if entry["passed"] is None else bool(entry["passed"])
                )
                output.append(entry)
            return output

    def get_risk_findings(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Fetch persisted risk findings, optionally filtered by ``run_id``."""
        query = "SELECT * FROM risk_findings"
        params: tuple[Any, ...] = ()
        if run_id is not None:
            query += " WHERE run_id = ?"
            params = (run_id,)
        query += " ORDER BY risk_id"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                entry = dict(row)
                entry["supporting_test_ids"] = json.loads(
                    entry.pop("supporting_test_ids_json")
                )
                entry["evidence"] = json.loads(entry.pop("evidence_json"))
                entry["original_evidence"] = json.loads(
                    entry.pop("original_evidence_json")
                )
                entry["automated_assessment"] = json.loads(
                    entry.pop("automated_assessment_json")
                )
                entry["human_reviewed"] = bool(entry["human_reviewed"])
                output.append(entry)
            return output

    def get_risk_status_history(self, risk_id: str) -> list[dict[str, Any]]:
        """Fetch the ordered status audit trail for a risk record."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM risk_status_history WHERE risk_id = ? ORDER BY id",
                (risk_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_recommendations(self, risk_id: str | None = None) -> list[dict[str, Any]]:
        """Fetch persisted mitigation recommendations."""
        query = "SELECT * FROM mitigation_recommendations"
        params: tuple[Any, ...] = ()
        if risk_id is not None:
            query += " WHERE risk_id = ?"
            params = (risk_id,)
        query += " ORDER BY recommendation_id"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                entry = dict(row)
                entry["supporting_test_ids"] = json.loads(
                    entry.pop("supporting_test_ids_json")
                )
                entry["evidence_triggers"] = json.loads(
                    entry.pop("evidence_triggers_json")
                )
                output.append(entry)
            return output

    def get_threshold_configs(self) -> list[dict[str, Any]]:
        """Fetch all saved trust threshold configurations."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trust_threshold_configs ORDER BY id"
            ).fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                entry = dict(row)
                entry["config"] = json.loads(entry.pop("config_json"))
                entry["is_universal_standard"] = bool(entry["is_universal_standard"])
                output.append(entry)
            return output

    def save_governance_json(self, run_id: str, governance_report: dict[str, Any]) -> None:
        """Persist a full governance JSON report keyed by ``run_id``."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO governance_reports (run_id, report_json, created_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    report_json = excluded.report_json,
                    created_at_utc = excluded.created_at_utc
                """,
                (run_id, json.dumps(governance_report), now),
            )
            conn.commit()

    def get_governance_json(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a persisted governance JSON report by ``run_id``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM governance_reports WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return json.loads(row["report_json"]) if row is not None else None

    def get_risk_by_id(self, risk_id: str) -> dict[str, Any] | None:
        """Fetch a single risk finding by ID."""
        for risk in self.get_risk_findings():
            if risk["risk_id"] == risk_id:
                return risk
        return None

    def update_risk_record(
        self,
        risk_id: str,
        *,
        changed_by: str,
        new_status: str | None = None,
        severity: str | None = None,
        likelihood: str | None = None,
        risk_level: str | None = None,
        assigned_owner: str | None = None,
        note: str = "",
        mark_reviewed: bool = True,
    ) -> dict[str, Any]:
        """Update status and/or human-reviewed severity without erasing original evidence."""
        if not changed_by.strip():
            raise ValueError("changed_by must be a non-empty string.")
        if new_status is not None and new_status not in ALLOWED_RISK_STATUSES:
            raise ValueError(
                f"Invalid status {new_status!r}; allowed values: {ALLOWED_RISK_STATUSES}."
            )

        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM risk_findings WHERE risk_id = ?",
                (risk_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Risk record not found: {risk_id}")

            old_status = str(row["status"])
            resolved_status = new_status if new_status is not None else old_status
            resolved_sev = severity if severity is not None else str(row["severity"])
            resolved_lik = likelihood if likelihood is not None else str(row["likelihood"])
            resolved_lvl = risk_level if risk_level is not None else str(row["risk_level"])
            resolved_owner = (
                assigned_owner if assigned_owner is not None else row["assigned_owner"]
            )
            resolved_note = note.strip() or row["review_notes"]

            conn.execute(
                """
                UPDATE risk_findings
                SET status = ?, severity = ?, likelihood = ?, risk_level = ?,
                    assigned_owner = ?, review_notes = ?, reviewed_at_utc = ?,
                    human_reviewed = ?, reviewer = ?
                WHERE risk_id = ?
                """,
                (
                    resolved_status,
                    resolved_sev,
                    resolved_lik,
                    resolved_lvl,
                    resolved_owner,
                    resolved_note,
                    now,
                    1 if mark_reviewed else row["human_reviewed"],
                    changed_by.strip() if mark_reviewed else row["reviewer"],
                    risk_id,
                ),
            )
            if new_status is not None and new_status != old_status or note.strip():
                conn.execute(
                    """
                    INSERT INTO risk_status_history (
                        risk_id, old_status, new_status, changed_by, note, changed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        risk_id,
                        old_status,
                        resolved_status,
                        changed_by.strip(),
                        note.strip() or f"Updated risk record (level={resolved_lvl}).",
                        now,
                    ),
                )
            conn.commit()

        updated = self.get_risk_by_id(risk_id)
        assert updated is not None
        return updated

    def create_user(
        self,
        *,
        user_id: str,
        username: str,
        password_hash: str,
        role: str,
    ) -> dict[str, Any]:
        """Insert a new user record with hashed password."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, username, password_hash, role, is_active, created_at_utc)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (user_id, username, password_hash, role, now),
            )
            conn.commit()
        return {
            "user_id": user_id,
            "username": username,
            "role": role,
            "is_active": True,
            "created_at_utc": now,
        }

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        """Fetch a user including ``password_hash`` for login verification."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["is_active"] = bool(data["is_active"])
            return data

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        """Fetch public user profile without ``password_hash``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, role, is_active, created_at_utc FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["is_active"] = bool(data["is_active"])
            return data

    def append_audit_event(
        self,
        *,
        event_id: str,
        user_id: str | None,
        username: str | None,
        action: str,
        resource: str,
        metadata_json: str,
        timestamp_utc: str,
        prev_hash: str,
        event_hash: str,
    ) -> None:
        """Append a single audit log row (never updates or deletes existing rows)."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    event_id, user_id, username, action, resource,
                    metadata_json, timestamp_utc, prev_hash, event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    user_id,
                    username,
                    action,
                    resource,
                    metadata_json,
                    timestamp_utc,
                    prev_hash,
                    event_hash,
                ),
            )
            conn.commit()

    def get_last_audit_hash(self) -> str:
        """Return the most recent ``event_hash`` or the genesis marker."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT event_hash FROM audit_logs ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            return str(row["event_hash"]) if row is not None else "0" * 64

    def list_audit_events(self, limit: int = 200, ascending: bool = False) -> list[dict[str, Any]]:
        """List audit events (newest first by default)."""
        order = "ASC" if ascending else "DESC"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_logs ORDER BY seq {order} LIMIT ?",
                (limit,),
            ).fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                entry = dict(row)
                entry["metadata"] = json.loads(entry.pop("metadata_json"))
                output.append(entry)
            return output
