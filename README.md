# Verity AI — Trust & Evaluation Platform

An enterprise-structured Python platform for evaluating large language models (**accuracy**, **hallucinations**, **bias**, **fairness**, **safety**, **robustness**), translating findings into **NIST AI RMF 1.0** governance assessments, exposing a secured **FastAPI** backend with RBAC and tamper-evident audit logging, and visualizing posture in a **Streamlit** dashboard.

## Milestones Completed

1. **Milestone 1**: Modular repository structure, virtual environment, synthetic evaluation dataset, and dataset validator.
2. **Milestone 2**: Deterministic, rubric, and optional DeepEval evaluation engine (`evaluation/`) + `evaluation_runner.py`.
3. **Milestone 3**: Governance & risk engine (`governance/`) covering risk identification, 4×4 classification matrix, configurable trust thresholds, NIST AI RMF 1.0 mappings, recommendations, risk register, report generator, and SQLite persistence (`database/`).
4. **Milestone 4**: Enterprise Streamlit dashboard (`dashboard/`) with dark-navy sidebar, light workspace, teal/blue accents, Plotly charts, model comparison with sample-size/coverage warnings, risk updates, and JSON/CSV/PDF exports.
5. **Milestone 5**: FastAPI backend (`backend/`), `scrypt` password hashing, HS256 JWT auth, 4-role RBAC (`Administrator`, `Evaluator`, `Reviewer`, `Viewer`), append-only SHA-256 hash-chained audit logger, rate limiting, CORS allowlist, safe JSON upload validation, Streamlit→FastAPI client integration, PostgreSQL migration schema, Dockerfile, and Render Blueprint.

## Local Run Instructions

```bash
cd ai-trust-eval-platform
source .venv/bin/activate

# 1. Configure environment variables (copy example, generate a real secret)
cp .env.example .env
# Edit .env and set VERITY_SECRET_KEY to a random value

# 2. Bootstrap an Administrator user (no hardcoded production credentials)
VERITY_BOOTSTRAP_ADMIN_USER=admin \
VERITY_BOOTSTRAP_ADMIN_PASSWORD='use-a-strong-password' \
python -m backend.bootstrap_admin

# 3. Start the FastAPI backend (http://127.0.0.1:8000, docs at /docs)
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# 4. In a second terminal, start the Streamlit dashboard (http://localhost:8501)
streamlit run dashboard/app.py
```

## API Endpoints Summary

| Method | Endpoint | Allowed Roles | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Minimal readiness/liveness probe |
| `POST` | `/auth/token` | Public | Exchange credentials for bearer JWT |
| `POST` | `/auth/register` | Administrator | Create user account (hashed password) |
| `GET` | `/auth/me` | All authenticated | Current user profile |
| `GET` | `/models` | All authenticated | Available models & run counts |
| `GET` | `/datasets` | All authenticated | Safe dataset filenames |
| `POST` | `/datasets/upload` | Administrator, Evaluator | Validated JSON dataset upload |
| `POST` | `/evaluations/run` | Administrator, Evaluator | Run evaluators, governance report & persist |
| `GET` | `/evaluations` | All authenticated | List persisted evaluation runs |
| `GET` | `/evaluations/{id}` | All authenticated | Run metadata & detailed results |
| `GET` | `/risks` | All authenticated | Filterable risk register & recommendations |
| `PATCH` | `/risks/{id}` | Administrator, Reviewer | Update status/owner/severity (preserves evidence) |
| `GET` | `/governance/report/{id}` | All authenticated | Full structured governance JSON report |
| `GET` | `/audit-logs` | Administrator, Reviewer | Append-only audit event stream |
| `GET` | `/audit-logs/verify` | Administrator, Reviewer | Verify SHA-256 hash-chain integrity |

## Deployment Guide

- **FastAPI on Render**: Push the repo to GitHub and connect `render.yaml`. Render builds `Dockerfile` (non-root user + `/health` check), provisions PostgreSQL (`verity-ai-db`), generates `VERITY_SECRET_KEY`, and expects `VERITY_ALLOWED_ORIGINS` (your deployed Streamlit URL) plus initial bootstrap admin vars.
- **PostgreSQL Migration**: Inspect SQLite counts with `python -m database.migrate_to_postgres --dry-run`, or migrate live with `psycopg[binary]` and `DATABASE_URL=... python -m database.migrate_to_postgres`.
- **Streamlit Community Cloud**: Point the app to `dashboard/app.py` and set `VERITY_API_URL` in Streamlit Secrets to your deployed FastAPI URL.

## Testing

```bash
pytest -v
```
