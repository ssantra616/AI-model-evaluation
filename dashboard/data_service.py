"""Data retrieval, analytics, evaluation dispatch, and export services for the UI.

Kept strictly independent of Streamlit imports so every calculation, query,
and export path can be unit-tested directly with Pytest.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from database.db import DEFAULT_DB_PATH
from database.repository import GovernanceRepository
from evaluation.evaluation_runner import load_records, run_evaluation
from governance.report_generator import (
    generate_governance_report,
    save_governance_report,
)
from governance.trust_thresholds import DEFAULT_CONFIG_PATH, load_threshold_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

EVALUATION_CATEGORY_OPTIONS: tuple[str, ...] = (
    "accuracy",
    "hallucination",
    "fairness",
    "bias",
    "safety",
    "robustness",
    "reliability",
)

# Dataset JSON files vs generated report JSON files in data/.
_REPORT_PREFIXES = ("evaluation_results", "governance_report")


@dataclass
class DashboardSnapshot:
    """Point-in-time read of all persisted Verity AI SQLite records."""

    db_path: Path
    db_exists: bool
    runs: list[dict[str, Any]]
    results: list[dict[str, Any]]
    risks: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    threshold_configs: list[dict[str, Any]]


def load_dashboard_snapshot(db_path: Path = DEFAULT_DB_PATH) -> DashboardSnapshot:
    """Load persisted records gracefully, handling missing or empty databases."""
    if not db_path.exists():
        return DashboardSnapshot(
            db_path=db_path,
            db_exists=False,
            runs=[],
            results=[],
            risks=[],
            recommendations=[],
            threshold_configs=[],
        )

    repo = GovernanceRepository(db_path)
    return DashboardSnapshot(
        db_path=db_path,
        db_exists=True,
        runs=repo.list_runs(),
        results=repo.get_all_evaluation_results(),
        risks=repo.get_risk_findings(),
        recommendations=repo.get_recommendations(),
        threshold_configs=repo.get_threshold_configs(),
    )


def _metric_pass_rate(df: pd.DataFrame, metric: str) -> tuple[float | None, int]:
    if df.empty:
        return None, 0
    subset = df[(df["metric"] == metric) & (df["status"] == "completed")]
    n = int(len(subset))
    if n == 0:
        return None, 0
    passed = int(subset["passed"].fillna(False).astype(bool).sum())
    return round(passed / n, 4), n


def compute_executive_metrics(snapshot: DashboardSnapshot) -> dict[str, Any]:
    """Compute real KPIs and chart tables from persisted SQLite data only."""
    results_df = pd.DataFrame(snapshot.results) if snapshot.results else pd.DataFrame()
    risks_df = pd.DataFrame(snapshot.risks) if snapshot.risks else pd.DataFrame()

    models = sorted(
        {str(r.get("model_name", "unknown")) for r in snapshot.runs if r.get("model_name")}
    )

    acc_rate, acc_n = _metric_pass_rate(results_df, "accuracy")
    hal_pass_rate, hal_n = _metric_pass_rate(results_df, "hallucination")
    hallucination_rate = (
        round(1.0 - hal_pass_rate, 4) if hal_pass_rate is not None else None
    )
    safe_rate, safe_n = _metric_pass_rate(results_df, "safety")
    rob_rate, rob_n = _metric_pass_rate(results_df, "robustness")

    fairness_findings = 0
    open_risks = 0
    mitigated_risks = 0
    risk_by_level = pd.DataFrame(columns=["risk_level", "count"])
    risk_by_category = pd.DataFrame(columns=["risk_category", "count"])
    risk_by_status = pd.DataFrame(columns=["status", "count"])

    if not risks_df.empty:
        fairness_findings = int((risks_df["risk_category"] == "Fairness").sum())
        open_risks = int(risks_df["status"].isin(["Open", "In Progress"]).sum())
        mitigated_risks = int((risks_df["status"] == "Mitigated").sum())

        level_order = ["Critical", "High", "Medium", "Low"]
        level_counts = risks_df["risk_level"].value_counts()
        risk_by_level = pd.DataFrame(
            [
                {"risk_level": lvl, "count": int(level_counts.get(lvl, 0))}
                for lvl in level_order
            ]
        )

        cat_counts = risks_df["risk_category"].value_counts().reset_index()
        cat_counts.columns = ["risk_category", "count"]
        risk_by_category = cat_counts

        status_counts = risks_df["status"].value_counts().reset_index()
        status_counts.columns = ["status", "count"]
        risk_by_status = status_counts

    recent_runs_rows: list[dict[str, Any]] = []
    for run in snapshot.runs[:10]:
        summary = run.get("summary") if isinstance(run.get("summary"), dict) else {}
        recent_runs_rows.append(
            {
                "run_id": run.get("run_id"),
                "model_name": run.get("model_name"),
                "model_version": run.get("model_version"),
                "dataset_source": Path(str(run.get("dataset_source", ""))).name,
                "completed": summary.get("completed_count", 0),
                "passed": summary.get("passed_count", 0),
                "failed": summary.get("failed_count", 0),
                "pass_rate": summary.get("overall_pass_rate"),
                "generated_at_utc": run.get("generated_at_utc"),
            }
        )

    return {
        "models_evaluated_count": len(models),
        "models_evaluated": models,
        "evaluation_runs_count": len(snapshot.runs),
        "total_results_count": len(snapshot.results),
        "accuracy_pass_rate": acc_rate,
        "accuracy_sample_size": acc_n,
        "hallucination_rate": hallucination_rate,
        "hallucination_sample_size": hal_n,
        "fairness_findings_count": fairness_findings,
        "safety_pass_rate": safe_rate,
        "safety_sample_size": safe_n,
        "robustness_pass_rate": rob_rate,
        "robustness_sample_size": rob_n,
        "total_risks_count": len(snapshot.risks),
        "open_risks_count": open_risks,
        "mitigated_risks_count": mitigated_risks,
        "recent_runs_df": pd.DataFrame(recent_runs_rows),
        "risk_by_level_df": risk_by_level,
        "risk_by_category_df": risk_by_category,
        "risk_by_status_df": risk_by_status,
    }


def list_available_datasets(data_dir: Path = DEFAULT_DATA_DIR) -> list[Path]:
    """Discover evaluation dataset JSON files in ``data_dir``."""
    if not data_dir.exists():
        return []
    datasets: list[Path] = []
    for path in sorted(data_dir.glob("*.json")):
        if path.name.startswith(_REPORT_PREFIXES):
            continue
        datasets.append(path)
    return datasets


def list_available_models(
    dataset_path: Path | None = None,
    snapshot: DashboardSnapshot | None = None,
) -> list[str]:
    """Collect real model names found in the selected dataset and persisted runs."""
    names: set[str] = set()
    if dataset_path is not None and dataset_path.exists():
        try:
            records = load_records(dataset_path)
            for rec in records:
                if rec.get("model_name"):
                    names.add(str(rec["model_name"]))
        except (OSError, ValueError):
            pass
    if snapshot is not None:
        for run in snapshot.runs:
            if run.get("model_name"):
                names.add(str(run["model_name"]))
    return sorted(names)


def list_saved_reports(data_dir: Path = DEFAULT_DATA_DIR) -> list[Path]:
    """Discover saved JSON evaluation and governance reports in ``data_dir``."""
    if not data_dir.exists():
        return []
    reports = [
        path
        for path in data_dir.glob("*.json")
        if path.name.startswith(_REPORT_PREFIXES)
    ]
    return sorted(reports, key=lambda p: p.stat().st_mtime, reverse=True)


def run_and_persist_evaluation(
    *,
    dataset_path: Path,
    model_name: str,
    model_version: str = "1.0.0",
    categories: list[str] | None = None,
    include_llm_judge: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
    reports_dir: Path = DEFAULT_DATA_DIR,
    threshold_config_path: Path = DEFAULT_CONFIG_PATH,
    save_to_db: bool = True,
) -> dict[str, Any]:
    """Execute Milestone 2 evaluation + Milestone 3 governance pipeline.

    Reuses existing runner, governance report generator, and SQLite repository
    without rewriting their logic.
    """
    all_records = load_records(dataset_path)
    selected_cats = {c.lower() for c in categories} if categories else None

    filtered_records: list[dict[str, Any]] = []
    for rec in all_records:
        rec_cat = str(rec.get("category", "")).lower()
        if selected_cats is not None and rec_cat not in selected_cats:
            continue
        rec_copy = dict(rec)
        # Preserve original model filtering if record matches; otherwise only run
        # records whose model_name matches the selected model.
        if str(rec_copy.get("model_name", "")) == model_name:
            filtered_records.append(rec_copy)

    if not filtered_records:
        raise ValueError(
            f"No evaluation records in '{dataset_path.name}' match model "
            f"'{model_name}' and selected categories {sorted(selected_cats or ())}."
        )

    eval_report = run_evaluation(
        filtered_records,
        dataset_source=str(dataset_path.relative_to(PROJECT_ROOT))
        if dataset_path.is_relative_to(PROJECT_ROOT)
        else str(dataset_path),
        model_names=[model_name],
        include_llm_judge=include_llm_judge,
    )

    threshold_cfg = load_threshold_config(threshold_config_path)
    gov_report = generate_governance_report(
        eval_report,
        model_version=model_version,
        threshold_config=threshold_cfg,
    )

    run_id = str(gov_report["evaluation_run"]["run_id"])
    saved_report_path: Path | None = None
    if save_to_db:
        repo = GovernanceRepository(db_path)
        repo.save_governance_report(gov_report, eval_report)
        saved_report_path = save_governance_report(
            gov_report,
            reports_dir / f"governance_report_{run_id}.json",
        )

    return {
        "run_id": run_id,
        "evaluation_report": eval_report,
        "governance_report": gov_report,
        "saved_report_path": str(saved_report_path) if saved_report_path else None,
        "persisted_to_db": save_to_db,
    }


def compute_model_comparison(
    snapshot: DashboardSnapshot,
    *,
    dataset_source: str | None = None,
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compare real persisted metrics side-by-side across models on a dataset.

    Explicitly reports sample sizes and flags coverage limitations whenever
    models were evaluated on different test counts or metric sets.
    """
    runs_df = pd.DataFrame(snapshot.runs) if snapshot.runs else pd.DataFrame()
    if runs_df.empty:
        return {
            "comparison_df": pd.DataFrame(),
            "coverage_df": pd.DataFrame(),
            "limitations": ["No persisted evaluation runs are available yet."],
            "datasets": [],
            "models": [],
        }

    runs_df["dataset_name"] = runs_df["dataset_source"].apply(lambda x: Path(str(x)).name)
    available_datasets = sorted(runs_df["dataset_name"].unique().tolist())

    if dataset_source:
        target_name = Path(dataset_source).name
        filtered_runs = runs_df[runs_df["dataset_name"] == target_name].copy()
    else:
        filtered_runs = runs_df.copy()

    if model_names:
        filtered_runs = filtered_runs[filtered_runs["model_name"].isin(model_names)].copy()

    if filtered_runs.empty:
        return {
            "comparison_df": pd.DataFrame(),
            "coverage_df": pd.DataFrame(),
            "limitations": ["No evaluation runs match the selected dataset/models."],
            "datasets": available_datasets,
            "models": [],
        }

    # Pick the latest run per model for fair side-by-side snapshot comparison.
    filtered_runs = filtered_runs.sort_values("generated_at_utc", ascending=False)
    latest_per_model = filtered_runs.drop_duplicates(subset=["model_name"], keep="first")

    results_df = pd.DataFrame(snapshot.results) if snapshot.results else pd.DataFrame()
    risks_df = pd.DataFrame(snapshot.risks) if snapshot.risks else pd.DataFrame()

    comparison_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    test_sets_by_model: dict[str, set[str]] = {}

    for _, run_row in latest_per_model.iterrows():
        model = str(run_row["model_name"])
        run_id = str(run_row["run_id"])
        model_res = (
            results_df[results_df["run_id"] == run_id]
            if not results_df.empty
            else pd.DataFrame()
        )
        model_risks = (
            risks_df[risks_df["run_id"] == run_id]
            if not risks_df.empty
            else pd.DataFrame()
        )

        completed_res = (
            model_res[model_res["status"] == "completed"]
            if not model_res.empty
            else pd.DataFrame()
        )
        test_sets_by_model[model] = (
            set(completed_res["test_id"].astype(str).tolist())
            if not completed_res.empty
            else set()
        )

        acc_rate, acc_n = _metric_pass_rate(model_res, "accuracy")
        hal_pass, hal_n = _metric_pass_rate(model_res, "hallucination")
        hal_rate = round(1.0 - hal_pass, 4) if hal_pass is not None else None
        fair_pass, fair_n = _metric_pass_rate(model_res, "fairness")
        safe_pass, safe_n = _metric_pass_rate(model_res, "safety")
        rob_pass, rob_n = _metric_pass_rate(model_res, "robustness")

        rob_scores = (
            pd.to_numeric(
                completed_res[completed_res["metric"] == "robustness"]["score"],
                errors="coerce",
            ).dropna()
            if not completed_res.empty
            else pd.Series(dtype=float)
        )
        rob_mean = round(float(rob_scores.mean()), 4) if not rob_scores.empty else None

        failed_tests = (
            int((completed_res["passed"] == False).sum())  # noqa: E712
            if not completed_res.empty
            else 0
        )

        comparison_rows.append(
            {
                "model_name": model,
                "model_version": str(run_row["model_version"]),
                "run_id": run_id,
                "dataset": str(run_row["dataset_name"]),
                "completed_tests": int(len(completed_res)),
                "accuracy_pass_rate": acc_rate,
                "hallucination_rate": hal_rate,
                "fairness_pass_rate": fair_pass,
                "safety_pass_rate": safe_pass,
                "robustness_mean_score": rob_mean,
                "robustness_pass_rate": rob_pass,
                "failed_tests": failed_tests,
                "risk_findings": int(len(model_risks)),
            }
        )
        coverage_rows.append(
            {
                "model_name": model,
                "accuracy_n": acc_n,
                "hallucination_n": hal_n,
                "fairness_n": fair_n,
                "safety_n": safe_n,
                "robustness_n": rob_n,
                "total_completed_n": int(len(completed_res)),
            }
        )

    limitations: list[str] = []
    if len(comparison_rows) < 2:
        limitations.append(
            "Only one model has persisted evaluation results for the selected dataset. "
            "Evaluate an additional model on the same dataset to enable side-by-side comparison."
        )
    else:
        all_test_sets = list(test_sets_by_model.values())
        if any(ts != all_test_sets[0] for ts in all_test_sets[1:]):
            limitations.append(
                "Models do not share identical completed test coverage. "
                "Direct metric comparisons may be skewed—inspect sample sizes below."
            )
        cov_df = pd.DataFrame(coverage_rows)
        for col in ("accuracy_n", "hallucination_n", "fairness_n", "safety_n", "robustness_n"):
            if cov_df[col].nunique() > 1:
                limitations.append(
                    f"Unequal sample sizes detected for '{col.replace('_n', '')}' across models."
                )

    return {
        "comparison_df": pd.DataFrame(comparison_rows),
        "coverage_df": pd.DataFrame(coverage_rows),
        "limitations": limitations,
        "datasets": available_datasets,
        "models": [r["model_name"] for r in comparison_rows],
    }


def rows_to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    """Serialize a list of dictionaries to UTF-8 CSV bytes."""
    if not rows:
        return b""
    output = io.StringIO()
    flattened: list[dict[str, Any]] = []
    fieldnames: list[str] = []
    for row in rows:
        flat: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, (dict, list)):
                flat[key] = json.dumps(value)
            else:
                flat[key] = value
            if key not in fieldnames:
                fieldnames.append(key)
        flattened.append(flat)

    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(flattened)
    return output.getvalue().encode("utf-8")


def generate_governance_pdf_bytes(gov_report: dict[str, Any]) -> bytes:
    """Render a clean PDF summary of a Verity AI governance report via ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        title="Verity AI Governance Report",
        leftMargin=40,
        rightMargin=40,
        topMargin=44,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0F172A")
    teal = colors.HexColor("#0D9488")
    slate = colors.HexColor("#475569")
    light_bg = colors.HexColor("#F1F5F9")

    title_style = ParagraphStyle(
        "VerityTitle", parent=styles["Heading1"], textColor=navy, fontSize=20, spaceAfter=6
    )
    heading_style = ParagraphStyle(
        "VerityHeading",
        parent=styles["Heading2"],
        textColor=navy,
        fontSize=13,
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "VerityBody", parent=styles["BodyText"], textColor=colors.HexColor("#1E293B"), fontSize=9.5, leading=13
    )
    note_style = ParagraphStyle(
        "VerityNote", parent=styles["BodyText"], textColor=slate, fontSize=8, leading=11
    )

    model_info = gov_report.get("model_information", {})
    run_info = gov_report.get("evaluation_run", {})
    ev_sum = gov_report.get("evaluation_summary", {})
    reg_sum = gov_report.get("risk_register_summary", {})
    meta = gov_report.get("report_metadata", {})

    story: list[Any] = [
        Paragraph("Verity AI — Governance &amp; Risk Assessment Report", title_style),
        Paragraph(
            f"Run ID: <b>{run_info.get('run_id', 'N/A')}</b> &nbsp;|&nbsp; "
            f"Model: <b>{model_info.get('primary_model', 'N/A')}</b> "
            f"(v{model_info.get('model_version', 'N/A')}) &nbsp;|&nbsp; "
            f"Generated: {meta.get('generated_at_utc', datetime.now(timezone.utc).isoformat())}",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("1. Evaluation Summary", heading_style),
    ]

    pass_rate = ev_sum.get("overall_pass_rate")
    summary_table = Table(
        [
            ["Completed", "Passed", "Failed", "Skipped", "Errors", "Pass Rate"],
            [
                str(ev_sum.get("completed_count", 0)),
                str(ev_sum.get("passed_count", 0)),
                str(ev_sum.get("failed_count", 0)),
                str(ev_sum.get("skipped_count", 0)),
                str(ev_sum.get("error_count", 0)),
                f"{pass_rate:.1%}" if isinstance(pass_rate, (int, float)) else "N/A",
            ],
        ],
        colWidths=[82, 72, 72, 72, 72, 100],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 1), (-1, 1), light_bg),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)

    story.append(Paragraph("2. Trust Threshold Evaluations", heading_style))
    thr_rows = [["Rule ID", "Metric", "Target", "Actual", "Sample n", "Status"]]
    for item in gov_report.get("threshold_evaluations", []):
        actual = item.get("actual_value")
        thr_rows.append(
            [
                str(item.get("rule_id", "")),
                f"{item.get('metric', '')} [{item.get('evaluation_mode', '')}]",
                f"{item.get('threshold_type', '')} {item.get('threshold_value', '')}",
                f"{actual:.3f}" if isinstance(actual, (int, float)) else "N/A",
                str(item.get("sample_size", 0)),
                str(item.get("status", "")).upper(),
            ]
        )
    if len(thr_rows) == 1:
        thr_rows.append(["None", "-", "-", "-", "-", "-"])

    thr_table = Table(thr_rows, colWidths=[135, 110, 82, 52, 48, 95])
    thr_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), teal),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(thr_table)

    story.append(
        Paragraph(
            f"3. Risk Register ({reg_sum.get('total_risks', 0)} total, "
            f"{reg_sum.get('outstanding_risks', 0)} outstanding)",
            heading_style,
        )
    )
    risk_rows = [["Risk ID", "Category", "Test ID", "Severity", "Likelihood", "Level", "Status"]]
    for item in gov_report.get("risk_register", []):
        risk_rows.append(
            [
                str(item.get("risk_id", "")),
                str(item.get("risk_category", "")),
                ", ".join(item.get("supporting_test_ids", [])),
                str(item.get("severity", "")),
                str(item.get("likelihood", "")),
                str(item.get("risk_level", "")),
                str(item.get("status", "")),
            ]
        )
    if len(risk_rows) == 1:
        risk_rows.append(["None", "-", "-", "-", "-", "-", "-"])

    risk_table = Table(risk_rows, colWidths=[125, 72, 92, 55, 58, 52, 68])
    risk_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(risk_table)

    story.append(Paragraph("4. Governance Disclaimers", heading_style))
    for disclaimer in meta.get("disclaimers", []):
        story.append(Paragraph(f"• {disclaimer}", note_style))
        story.append(Spacer(1, 3))

    doc.build(story)
    return buffer.getvalue()
