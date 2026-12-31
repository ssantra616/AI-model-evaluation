"""Pytest integration tests for database SQLite persistence layer."""

from __future__ import annotations

from pathlib import Path

from database.repository import GovernanceRepository
from governance.report_generator import (
    DEFAULT_EVAL_REPORT_PATH,
    generate_governance_report,
)
from governance.risk_identifier import load_evaluation_report


def test_sqlite_persists_full_governance_run_and_status_history(tmp_path: Path) -> None:
    db_path = tmp_path / "test_verity.db"
    eval_report = load_evaluation_report(DEFAULT_EVAL_REPORT_PATH)
    gov_report = generate_governance_report(eval_report, model_version="1.0.0-synthetic")

    repo = GovernanceRepository(db_path)
    repo.save_governance_report(gov_report, eval_report)

    run_id = gov_report["evaluation_run"]["run_id"]
    stored_run = repo.get_run(run_id)
    assert stored_run is not None
    assert stored_run["model_name"] == "synthetic-model-v1"

    stored_results = repo.get_evaluation_results(run_id)
    assert len(stored_results) == 14

    stored_configs = repo.get_threshold_configs()
    assert len(stored_configs) == 1
    assert stored_configs[0]["is_universal_standard"] is False

    stored_risks = repo.get_risk_findings(run_id)
    assert len(stored_risks) == 9

    stored_recs = repo.get_recommendations()
    assert len(stored_recs) == 9

    # Update one risk's status and confirm original evidence remains intact.
    target_risk = stored_risks[0]
    original_evidence = target_risk["original_evidence"]
    repo.update_risk_status(
        target_risk["risk_id"],
        "In Progress",
        changed_by="ml-governance",
        note="Assigned remediation ticket.",
        assigned_owner="bob",
    )

    reloaded = next(r for r in repo.get_risk_findings(run_id) if r["risk_id"] == target_risk["risk_id"])
    assert reloaded["status"] == "In Progress"
    assert reloaded["assigned_owner"] == "bob"
    assert reloaded["original_evidence"] == original_evidence

    history = repo.get_risk_status_history(target_risk["risk_id"])
    assert len(history) == 2
    assert history[0]["new_status"] == "Open"
    assert history[1]["new_status"] == "In Progress"
    assert history[1]["changed_by"] == "ml-governance"

    # Re-saving the same governance run must not wipe status history or duplicate risks.
    repo.save_governance_report(gov_report, eval_report)
    assert len(repo.get_risk_findings(run_id)) == 9
    reloaded_again = next(
        r for r in repo.get_risk_findings(run_id) if r["risk_id"] == target_risk["risk_id"]
    )
    assert reloaded_again["status"] == "In Progress"
