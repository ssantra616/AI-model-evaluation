-- PostgreSQL deployment schema matching Verity AI SQLite tables 1:1.

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    generated_at_utc TIMESTAMPTZ NOT NULL,
    include_llm_judge BOOLEAN NOT NULL DEFAULT FALSE,
    summary_json JSONB NOT NULL,
    metadata_json JSONB NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES evaluation_runs(run_id) ON DELETE CASCADE,
    test_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    evaluation_mode TEXT NOT NULL,
    method TEXT NOT NULL,
    model_name TEXT NOT NULL,
    score DOUBLE PRECISION,
    passed BOOLEAN,
    threshold DOUBLE PRECISION,
    status TEXT NOT NULL,
    explanation TEXT NOT NULL,
    evidence_json JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS trust_threshold_configs (
    id BIGSERIAL PRIMARY KEY,
    config_version TEXT NOT NULL,
    profile_name TEXT NOT NULL,
    is_universal_standard BOOLEAN NOT NULL DEFAULT FALSE,
    disclaimer TEXT NOT NULL,
    config_json JSONB NOT NULL,
    saved_at_utc TIMESTAMPTZ NOT NULL,
    UNIQUE (profile_name, config_version)
);

CREATE TABLE IF NOT EXISTS risk_findings (
    risk_id TEXT PRIMARY KEY,
    finding_id TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES evaluation_runs(run_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    risk_category TEXT NOT NULL,
    description TEXT NOT NULL,
    severity TEXT NOT NULL,
    likelihood TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    supporting_test_ids_json JSONB NOT NULL,
    evidence_json JSONB NOT NULL,
    original_evidence_json JSONB NOT NULL,
    recommended_mitigation TEXT NOT NULL,
    assigned_owner TEXT,
    status TEXT NOT NULL,
    human_reviewed BOOLEAN NOT NULL DEFAULT FALSE,
    reviewer TEXT,
    review_notes TEXT,
    automated_assessment_json JSONB NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL,
    reviewed_at_utc TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS mitigation_recommendations (
    recommendation_id TEXT PRIMARY KEY,
    risk_id TEXT NOT NULL REFERENCES risk_findings(risk_id) ON DELETE CASCADE,
    risk_category TEXT NOT NULL,
    priority TEXT NOT NULL,
    action TEXT NOT NULL,
    rationale TEXT NOT NULL,
    verification_step TEXT NOT NULL,
    supporting_test_ids_json JSONB NOT NULL,
    evidence_triggers_json JSONB NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_status_history (
    id BIGSERIAL PRIMARY KEY,
    risk_id TEXT NOT NULL REFERENCES risk_findings(risk_id) ON DELETE CASCADE,
    old_status TEXT,
    new_status TEXT NOT NULL,
    changed_by TEXT NOT NULL,
    note TEXT NOT NULL,
    changed_at_utc TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at_utc TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    seq BIGSERIAL PRIMARY KEY,
    event_id TEXT NOT NULL UNIQUE,
    user_id TEXT,
    username TEXT,
    action TEXT NOT NULL,
    resource TEXT NOT NULL,
    metadata_json JSONB NOT NULL,
    timestamp_utc TIMESTAMPTZ NOT NULL,
    prev_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS governance_reports (
    run_id TEXT PRIMARY KEY REFERENCES evaluation_runs(run_id) ON DELETE CASCADE,
    report_json JSONB NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL
);
