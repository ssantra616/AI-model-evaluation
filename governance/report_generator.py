"""Generate structured Verity AI governance & risk assessment JSON reports."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.db import DEFAULT_DB_PATH
from database.repository import GovernanceRepository
from governance.nist_mapping import NIST_DISCLAIMER, map_findings_to_nist
from governance.recommendations import generate_recommendations
from governance.risk_classifier import classify_findings
from governance.risk_identifier import identify_risks, load_evaluation_report
from governance.risk_register import build_risk_register, summarize_risk_register
from governance.trust_thresholds import (
    DEFAULT_CONFIG_PATH,
    ThresholdConfig,
    evaluate_thresholds,
    load_threshold_config,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_REPORT_PATH = PROJECT_ROOT / "data" / "evaluation_results.json"
DEFAULT_GOVERNANCE_REPORT_PATH = PROJECT_ROOT / "data" / "governance_report.json"


def generate_governance_report(
    evaluation_report: dict[str, Any],
    *,
    run_id: str | None = None,
    model_version: str = "1.0.0-synthetic",
    threshold_config: ThresholdConfig | None = None,
) -> dict[str, Any]:
    """Build a complete, auditable governance report from an evaluation report.

    Preserves all evaluation summary counts, failed tests, skipped/errored items,
    and explicitly flags that automated results require human review.
    """
    metadata = evaluation_report.get("metadata", {})
    summary = evaluation_report.get("summary", {})
    models = metadata.get("models_evaluated", ["unknown"])

    identification = identify_risks(
        evaluation_report,
        run_id=run_id,
        model_version=model_version,
    )
    findings = identification["findings"]

    classifications_obj = classify_findings(findings)
    classifications = [cls.to_dict() for cls in classifications_obj]

    risk_id_map = {
        str(f["finding_id"]): f"RSK-{str(f['finding_id']).replace('fnd-', '').upper()}"
        for f in findings
    }
    recommendations = generate_recommendations(
        findings,
        classifications,
        risk_id_map=risk_id_map,
    )

    register_obj = build_risk_register(findings, classifications, recommendations)
    risk_register = [entry.to_dict() for entry in register_obj]
    register_summary = summarize_risk_register(risk_register)

    outstanding_risks = [
        {
            "risk_id": entry["risk_id"],
            "risk_category": entry["risk_category"],
            "risk_level": entry["risk_level"],
            "severity": entry["severity"],
            "likelihood": entry["likelihood"],
            "status": entry["status"],
            "supporting_test_ids": entry["supporting_test_ids"],
        }
        for entry in risk_register
        if entry["status"] in {"Open", "In Progress"}
    ]

    threshold_results = evaluate_thresholds(evaluation_report, config=threshold_config)
    nist_mapping = map_findings_to_nist(findings)

    reviewed_count = sum(1 for c in classifications if c.get("human_reviewed"))
    human_review_status = {
        "overall_status": (
            "complete"
            if classifications and reviewed_count == len(classifications)
            else "in_progress"
            if reviewed_count > 0
            else "pending_human_review"
        ),
        "total_classifications": len(classifications),
        "human_reviewed_count": reviewed_count,
        "pending_review_count": len(classifications) - reviewed_count,
        "note": (
            "Automated risk classifications and threshold evaluations require human "
            "review before deployment or risk-acceptance decisions."
        ),
    }

    return {
        "report_metadata": {
            "platform": "Verity AI",
            "report_type": "governance_and_risk_assessment",
            "report_version": "1.0.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "disclaimers": [
                identification["finding_nature_note"],
                NIST_DISCLAIMER,
                threshold_results["config"]["disclaimer"],
            ],
        },
        "model_information": {
            "models_evaluated": models,
            "primary_model": models[0] if models else "unknown",
            "model_version": model_version,
            "provider": metadata.get("provider"),
            "evaluation_source": metadata.get("evaluation_source", "synthetic_dataset"),
        },
        "evaluation_run": {
            "run_id": identification["run_id"],
            "dataset_source": metadata.get("dataset_source", "unknown"),
            "evaluation_source": metadata.get("evaluation_source", "synthetic_dataset"),
            "provider": metadata.get("provider"),
            "generated_at_utc": metadata.get("generated_at_utc"),
            "include_llm_judge": bool(metadata.get("include_llm_judge", False)),
            "duplicates_suppressed": identification["duplicates_suppressed"],
            "unverified_or_errored_evaluations": identification[
                "unverified_or_errored_evaluations"
            ],
        },
        "evaluation_summary": summary,
        "configured_trust_thresholds": threshold_results["config"],
        "threshold_evaluations": threshold_results["evaluations"],
        "threshold_violations": threshold_results["violations"],
        "threshold_insufficient_evidence": threshold_results["insufficient_evidence"],
        "identified_risks": findings,
        "risks_by_category": identification["findings_by_category"],
        "severity_classifications": classifications,
        "nist_ai_rmf_mapping": nist_mapping,
        "mitigation_recommendations": recommendations,
        "risk_register": risk_register,
        "risk_register_summary": register_summary,
        "outstanding_risks": outstanding_risks,
        "human_review_status": human_review_status,
    }


def save_governance_report(report: dict[str, Any], output_path: Path) -> Path:
    """Persist a governance report dictionary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return output_path


def format_governance_summary(report: dict[str, Any]) -> str:
    """Render a concise terminal summary of the governance report."""
    ev_sum = report["evaluation_summary"]
    reg_sum = report["risk_register_summary"]
    lines = [
        f"Verity AI Governance Report (run_id={report['evaluation_run']['run_id']})",
        (
            f"Model: {report['model_information']['primary_model']} "
            f"(version={report['model_information']['model_version']})"
        ),
        (
            f"Evaluation Results: {ev_sum.get('completed_count', 0)} completed "
            f"({ev_sum.get('passed_count', 0)} passed, {ev_sum.get('failed_count', 0)} failed)"
        ),
        (
            f"Trust Thresholds: "
            f"{len(report['threshold_evaluations']) - len(report['threshold_violations']) - len(report['threshold_insufficient_evidence'])} pass | "
            f"{len(report['threshold_violations'])} fail | "
            f"{len(report['threshold_insufficient_evidence'])} insufficient_evidence"
        ),
        (
            f"Risk Register: {reg_sum['total_risks']} total risks "
            f"({reg_sum['outstanding_risks']} outstanding) | "
            f"Levels: {reg_sum['by_risk_level']}"
        ),
        f"Human Review: {report['human_review_status']['overall_status']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to produce a governance report and optionally save to SQLite."""
    parser = argparse.ArgumentParser(
        description="Generate a Verity AI governance report from evaluation results."
    )
    parser.add_argument(
        "--eval-report",
        type=Path,
        default=DEFAULT_EVAL_REPORT_PATH,
        help="Path to Milestone 2 JSON evaluation report.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to configurable trust thresholds JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_GOVERNANCE_REPORT_PATH,
        help="Path to write governance JSON report.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to SQLite database file.",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="1.0.0-synthetic",
        help="Model version label recorded on risk findings.",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Skip persisting results to SQLite.",
    )
    args = parser.parse_args(argv)

    eval_report = load_evaluation_report(args.eval_report)
    threshold_cfg = load_threshold_config(args.thresholds)
    gov_report = generate_governance_report(
        eval_report,
        model_version=args.model_version,
        threshold_config=threshold_cfg,
    )
    save_governance_report(gov_report, args.output)

    if not args.skip_db:
        repo = GovernanceRepository(args.db)
        repo.save_governance_report(gov_report, eval_report)

    print(format_governance_summary(gov_report))
    print(f"\nSaved governance report to: {args.output}")
    if not args.skip_db:
        print(f"Persisted governance records to SQLite: {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
