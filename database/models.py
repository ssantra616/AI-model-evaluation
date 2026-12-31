"""Schema definitions and lightweight record models for SQLite persistence."""

from __future__ import annotations

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    generated_at_utc TEXT NOT NULL,
    include_llm_judge INTEGER NOT NULL,
    summary_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    test_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    evaluation_mode TEXT NOT NULL,
    method TEXT NOT NULL,
    model_name TEXT NOT NULL,
    score REAL,
    passed INTEGER,
    threshold REAL,
    status TEXT NOT NULL,
    explanation TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS trust_threshold_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    config_version TEXT NOT NULL,
    profile_name TEXT NOT NULL,
    is_universal_standard INTEGER NOT NULL,
    disclaimer TEXT NOT NULL,
    config_json TEXT NOT NULL,
    saved_at_utc TEXT NOT NULL,
    UNIQUE (profile_name, config_version)
);

CREATE TABLE IF NOT EXISTS risk_findings (
    risk_id TEXT PRIMARY KEY,
    finding_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    risk_category TEXT NOT NULL,
    description TEXT NOT NULL,
    severity TEXT NOT NULL,
    likelihood TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    supporting_test_ids_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    original_evidence_json TEXT NOT NULL,
    recommended_mitigation TEXT NOT NULL,
    assigned_owner TEXT,
    status TEXT NOT NULL,
    human_reviewed INTEGER NOT NULL DEFAULT 0,
    reviewer TEXT,
    review_notes TEXT,
    automated_assessment_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    reviewed_at_utc TEXT,
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS mitigation_recommendations (
    recommendation_id TEXT PRIMARY KEY,
    risk_id TEXT NOT NULL,
    risk_category TEXT NOT NULL,
    priority TEXT NOT NULL,
    action TEXT NOT NULL,
    rationale TEXT NOT NULL,
    verification_step TEXT NOT NULL,
    supporting_test_ids_json TEXT NOT NULL,
    evidence_triggers_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (risk_id) REFERENCES risk_findings(risk_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS risk_status_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    risk_id TEXT NOT NULL,
    old_status TEXT,
    new_status TEXT NOT NULL,
    changed_by TEXT NOT NULL,
    note TEXT NOT NULL,
    changed_at_utc TEXT NOT NULL,
    FOREIGN KEY (risk_id) REFERENCES risk_findings(risk_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    user_id TEXT,
    username TEXT,
    action TEXT NOT NULL,
    resource TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS governance_reports (
    run_id TEXT PRIMARY KEY,
    report_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id) ON DELETE CASCADE
);
"""
