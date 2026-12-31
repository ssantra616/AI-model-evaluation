"""Pytest suite for Milestone 5: FastAPI endpoints, RBAC, security, and audit chain."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.audit_logger import AuditLogger
from backend.config import Settings
from backend.main import create_app
from backend.security import hash_password, redact_sensitive_data, verify_password
from database.migrate_to_postgres import inspect_sqlite_counts
from database.repository import GovernanceRepository
from evaluation.validate_dataset import DEFAULT_DATASET_PATH


@pytest.fixture()
def api_env(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # Copy synthetic datasets into isolated temp dir.
    src_dir = DEFAULT_DATASET_PATH.parent
    shutil.copy2(src_dir / "milestone2_eval_suite.json", data_dir / "milestone2_eval_suite.json")
    db_path = tmp_path / "verity_test.db"

    settings = Settings(
        env="testing",
        secret_key="test-only-random-signing-key-32bytes-min",
        token_expire_minutes=30,
        db_path=db_path,
        data_dir=data_dir,
        allowed_origins=("http://localhost:8501",),
        rate_limit_requests=200,
        rate_limit_window_seconds=60,
        max_upload_bytes=102400,
    )
    app = create_app(settings)
    repo: GovernanceRepository = app.state.repo

    # Seed one user per role in isolated test DB.
    for role, uname in [
        ("Administrator", "admin_user"),
        ("Evaluator", "eval_user"),
        ("Reviewer", "review_user"),
        ("Viewer", "view_user"),
    ]:
        repo.create_user(
            user_id=f"usr-{uname}",
            username=uname,
            password_hash=hash_password("TestPass123!"),
            role=role,
        )

    client = TestClient(app)
    return client, app, repo, db_path, data_dir


def _login_headers(client: TestClient, username: str, password: str = "TestPass123!") -> dict[str, str]:
    resp = client.post("/auth/token", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_password_hashing_and_redaction() -> None:
    hashed = hash_password("StrongPassword!1")
    assert hashed.startswith("scrypt$")
    assert verify_password("StrongPassword!1", hashed) is True
    assert verify_password("WrongPassword", hashed) is False
    assert "StrongPassword" not in hashed

    redacted = redact_sensitive_data({"user": "a", "password": "secret", "nested": {"api_key": "sk-123"}})
    assert redacted["password"] == "[REDACTED]"
    assert redacted["nested"]["api_key"] == "[REDACTED]"
    assert redacted["user"] == "a"


def test_health_is_public_and_security_headers_present(api_env) -> None:
    client, *_ = api_env
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"


def test_unauthenticated_and_invalid_credentials_rejected(api_env) -> None:
    client, *_ = api_env
    assert client.get("/models").status_code == 401
    assert client.get("/evaluations").status_code == 401
    assert client.get("/risks").status_code == 401
    assert client.post("/evaluations/run", json={"dataset_filename": "x.json", "model_name": "m"}).status_code == 401

    bad_login = client.post("/auth/token", json={"username": "admin_user", "password": "wrong"})
    assert bad_login.status_code == 401
    assert "error" in bad_login.json()

    bad_token = client.get("/models", headers={"Authorization": "Bearer not-a-real-jwt"})
    assert bad_token.status_code == 401


def test_rbac_permissions_across_all_four_roles(api_env) -> None:
    client, *_ = api_env
    admin_h = _login_headers(client, "admin_user")
    eval_h = _login_headers(client, "eval_user")
    rev_h = _login_headers(client, "review_user")
    view_h = _login_headers(client, "view_user")

    # Viewer can read models/evaluations/risks, cannot run evals, register, patch risks, or view audit logs.
    assert client.get("/models", headers=view_h).status_code == 200
    assert client.post(
        "/evaluations/run",
        headers=view_h,
        json={"dataset_filename": "milestone2_eval_suite.json", "model_name": "synthetic-model-v1"},
    ).status_code == 403
    assert client.get("/audit-logs", headers=view_h).status_code == 403
    assert client.post(
        "/auth/register",
        headers=view_h,
        json={"username": "new_user", "password": "Password123!", "role": "Viewer"},
    ).status_code == 403

    # Evaluator can run evaluations, cannot patch risks or view audit logs.
    run_resp = client.post(
        "/evaluations/run",
        headers=eval_h,
        json={
            "dataset_filename": "milestone2_eval_suite.json",
            "model_name": "synthetic-model-v1",
            "model_version": "1.0.0-api-test",
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    run_id = run_resp.json()["run_id"]
    assert run_resp.json()["summary"]["completed_count"] == 14
    assert run_resp.json()["risk_count"] == 9
    assert client.get("/audit-logs", headers=eval_h).status_code == 403

    # Fetch evaluation details, governance report, and risks.
    assert client.get(f"/evaluations/{run_id}", headers=view_h).status_code == 200
    gov_resp = client.get(f"/governance/report/{run_id}", headers=view_h)
    assert gov_resp.status_code == 200
    assert gov_resp.json()["risk_register_summary"]["total_risks"] == 9

    risks = client.get("/risks", headers=rev_h).json()["risks"]
    risk_id = risks[0]["risk_id"]
    orig_evidence = risks[0]["original_evidence"]

    # Evaluator cannot patch risk.
    assert client.patch(f"/risks/{risk_id}", headers=eval_h, json={"status": "In Progress"}).status_code == 403

    # Reviewer CAN patch risk status & severity while preserving original evidence.
    patch_resp = client.patch(
        f"/risks/{risk_id}",
        headers=rev_h,
        json={
            "status": "In Progress",
            "severity": "Medium",
            "likelihood": "Low",
            "assigned_owner": "sec-owner",
            "note": "Mitigation underway.",
        },
    )
    assert patch_resp.status_code == 200, patch_resp.text
    updated_risk = patch_resp.json()["risk"]
    assert updated_risk["status"] == "In Progress"
    assert updated_risk["risk_level"] == "Low"
    assert updated_risk["original_evidence"] == orig_evidence

    # Admin can register a new user and view/verify audit logs.
    reg_resp = client.post(
        "/auth/register",
        headers=admin_h,
        json={"username": "auditor_1", "password": "Password123!", "role": "Viewer"},
    )
    assert reg_resp.status_code == 201
    audit_resp = client.get("/audit-logs", headers=admin_h)
    assert audit_resp.status_code == 200
    actions = {e["action"] for e in audit_resp.json()["events"]}
    assert {
        "auth.login_succeeded",
        "evaluation.initiated",
        "evaluation.completed",
        "model.selected",
        "risk.created",
        "risk.status_updated",
        "risk.severity_updated",
        "governance.report_generated",
        "governance.report_viewed",
        "auth.user_created",
    }.issubset(actions)


def test_path_traversal_and_safe_upload_validation(api_env) -> None:
    client, *_ = api_env
    eval_h = _login_headers(client, "eval_user")

    traversal = client.post(
        "/evaluations/run",
        headers=eval_h,
        json={"dataset_filename": "../../etc/passwd", "model_name": "synthetic-model-v1"},
    )
    assert traversal.status_code == 400

    bad_ext = client.post(
        "/datasets/upload",
        headers=eval_h,
        files={"file": ("evil.py", b"print('hi')", "text/plain")},
    )
    assert bad_ext.status_code == 400

    bad_schema = client.post(
        "/datasets/upload",
        headers=eval_h,
        files={"file": ("bad.json", b'[{"id": "only-id"}]', "application/json")},
    )
    assert bad_schema.status_code == 400

    valid_payload = json.loads((DEFAULT_DATASET_PATH).read_text(encoding="utf-8"))
    ok_upload = client.post(
        "/datasets/upload",
        headers=eval_h,
        files={
            "file": (
                "custom_eval.json",
                json.dumps(valid_payload).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert ok_upload.status_code == 201
    assert ok_upload.json()["record_count"] == 6


def test_audit_hash_chain_detects_tampering(api_env) -> None:
    client, app, repo, db_path, _ = api_env
    admin_h = _login_headers(client, "admin_user")

    verify_ok = client.get("/audit-logs/verify", headers=admin_h)
    assert verify_ok.status_code == 200
    assert verify_ok.json()["valid"] is True

    # Simulate direct SQL tampering inside SQLite.
    conn = sqlite3.connect(str(db_path))
    conn.execute("UPDATE audit_logs SET action = 'tampered.action' WHERE seq = 1")
    conn.commit()
    conn.close()

    verify_bad = AuditLogger(repo).verify_chain()
    assert verify_bad["valid"] is False
    assert verify_bad["broken_at_event_id"] is not None


def test_rate_limiter_enforces_429(tmp_path: Path) -> None:
    settings = Settings(
        env="testing",
        secret_key="test-only-random-signing-key-32bytes-min",
        token_expire_minutes=30,
        db_path=tmp_path / "rl.db",
        data_dir=tmp_path / "data",
        allowed_origins=("http://localhost:8501",),
        rate_limit_requests=10,
        rate_limit_window_seconds=60,
        max_upload_bytes=10240,
    )
    client = TestClient(create_app(settings))
    statuses = [client.get("/models").status_code for _ in range(12)]
    assert 429 in statuses


def test_postgres_migration_dry_run_inspects_sqlite(api_env) -> None:
    _, _, _, db_path, _ = api_env
    counts = inspect_sqlite_counts(db_path)
    assert counts["users"] == 4
    assert "audit_logs" in counts
    assert "governance_reports" in counts
