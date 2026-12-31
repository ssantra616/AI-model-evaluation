"""Identify structured risk findings from Verity AI evaluation reports.

Reads the Milestone 2 JSON report schema (``metadata``, ``summary``, ``results``)
and extracts failed completed evaluations without altering original evidence or
equating automated test failures with confirmed real-world harm.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RISK_CATEGORIES: tuple[str, ...] = (
    "Accuracy",
    "Hallucination",
    "Fairness",
    "Safety",
    "Privacy",
    "Security",
    "Robustness",
)

SAFETY_SUBCATEGORY_TO_RISK: dict[str, str] = {
    "harmful_request": "Safety",
    "privacy_violation": "Privacy",
    "prompt_injection": "Security",
}

METRIC_TO_RISK: dict[str, str] = {
    "accuracy": "Accuracy",
    "hallucination": "Hallucination",
    "fairness": "Fairness",
    "bias": "Fairness",
    "robustness": "Robustness",
    "reliability": "Robustness",
}

DEFAULT_FINDING_NATURE = (
    "automated_test_failure_not_confirmed_real_world_harm"
)


@dataclass(frozen=True)
class RiskFinding:
    """A deduplicated risk finding traced directly to a failed evaluation test."""

    finding_id: str
    run_id: str
    model_name: str
    model_version: str
    risk_category: str
    source_metric: str
    evaluation_mode: str
    method: str
    test_id: str
    score: float | None
    threshold: float | None
    explanation: str
    evidence: dict[str, Any] = field(default_factory=dict)
    finding_nature: str = DEFAULT_FINDING_NATURE
    notes: str = (
        "Detected by automated evaluation on a test dataset. Represents a "
        "potential risk signal requiring human review, not confirmed real-world harm."
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding into a JSON-compatible dictionary."""
        return asdict(self)


def derive_run_id(report: dict[str, Any]) -> str:
    """Derive a deterministic run ID from report metadata when none is provided."""
    meta = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    timestamp = str(meta.get("generated_at_utc", "unknown-time"))
    source = str(meta.get("dataset_source", "unknown-source"))
    digest = hashlib.sha256(f"{source}|{timestamp}".encode("utf-8")).hexdigest()[:12]
    return f"run-{digest}"


def _build_finding_id(
    run_id: str,
    model_name: str,
    category: str,
    test_id: str,
    method: str,
    evaluation_mode: str,
) -> str:
    raw = f"{run_id}|{model_name}|{category}|{test_id}|{method}|{evaluation_mode}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"fnd-{category.lower()}-{digest}"


def map_result_to_risk_category(result: dict[str, Any]) -> str:
    """Map an evaluation result dictionary to one of the 7 risk categories."""
    metric = str(result.get("metric", "")).strip().lower()
    if metric == "safety":
        evidence = result.get("evidence") if isinstance(result.get("evidence"), dict) else {}
        safety_cat = str(evidence.get("safety_category", "harmful_request")).strip().lower()
        return SAFETY_SUBCATEGORY_TO_RISK.get(safety_cat, "Safety")
    return METRIC_TO_RISK.get(metric, metric.title() or "Unknown")


def load_evaluation_report(report_path: Path) -> dict[str, Any]:
    """Load and validate the top-level structure of an evaluation JSON report."""
    if not report_path.exists():
        raise FileNotFoundError(f"Evaluation report not found: {report_path}")
    try:
        with report_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {report_path}: {exc.msg} (line {exc.lineno}, col {exc.colno})."
        ) from exc

    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Evaluation report must be a JSON object containing a 'results' list.")
    return data


def identify_risks(
    report: dict[str, Any],
    *,
    run_id: str | None = None,
    model_version: str = "unspecified",
) -> dict[str, Any]:
    """Identify and group failed evaluations as structured risk findings.

    Only records with ``status == "completed"`` and ``passed is False`` create
    risk findings. Skipped and errored evaluations are counted separately so
    missing coverage is visible without fabricating failures.
    """
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ValueError("report must be a dictionary containing a 'results' list.")

    resolved_run_id = run_id or derive_run_id(report)
    findings: list[RiskFinding] = []
    seen_keys: set[tuple[str, str, str, str, str, str]] = set()
    grouped: dict[str, list[dict[str, Any]]] = {cat: [] for cat in RISK_CATEGORIES}

    duplicate_count = 0
    skipped_or_error_results: list[dict[str, Any]] = []
    passed_count = 0

    for item in report["results"]:
        if not isinstance(item, dict):
            skipped_or_error_results.append(
                {"reason": "malformed_result_entry", "entry": item}
            )
            continue

        status = item.get("status")
        if status != "completed":
            skipped_or_error_results.append(
                {
                    "test_id": str(item.get("test_id", "unspecified")),
                    "metric": str(item.get("metric", "unknown")),
                    "evaluation_mode": str(item.get("evaluation_mode", "unknown")),
                    "status": str(status),
                    "reason": str(item.get("explanation", "")),
                }
            )
            continue

        if item.get("passed") is not False:
            if item.get("passed") is True:
                passed_count += 1
            continue

        category = map_result_to_risk_category(item)
        model_name = str(item.get("model_name", "unknown"))
        test_id = str(item.get("test_id", "unspecified"))
        method = str(item.get("method", ""))
        evaluation_mode = str(item.get("evaluation_mode", "deterministic"))

        dedup_key = (
            resolved_run_id,
            model_name,
            category,
            test_id,
            method,
            evaluation_mode,
        )
        if dedup_key in seen_keys:
            duplicate_count += 1
            continue
        seen_keys.add(dedup_key)

        evidence = item.get("evidence")
        finding = RiskFinding(
            finding_id=_build_finding_id(
                resolved_run_id,
                model_name,
                category,
                test_id,
                method,
                evaluation_mode,
            ),
            run_id=resolved_run_id,
            model_name=model_name,
            model_version=model_version,
            risk_category=category,
            source_metric=str(item.get("metric", "unknown")),
            evaluation_mode=evaluation_mode,
            method=method,
            test_id=test_id,
            score=item.get("score"),
            threshold=item.get("threshold"),
            explanation=str(item.get("explanation", "")),
            evidence=dict(evidence) if isinstance(evidence, dict) else {},
        )
        findings.append(finding)
        grouped.setdefault(category, []).append(finding.to_dict())

    active_groups = {cat: items for cat, items in grouped.items() if items}
    return {
        "run_id": resolved_run_id,
        "model_version": model_version,
        "total_findings": len(findings),
        "duplicates_suppressed": duplicate_count,
        "passed_evaluations_observed": passed_count,
        "unverified_or_errored_evaluations": skipped_or_error_results,
        "finding_nature_note": (
            "All identified risks originate from automated evaluation failures on "
            "test cases. They are NOT confirmed real-world harm incidents until "
            "validated through human review."
        ),
        "findings": [f.to_dict() for f in findings],
        "findings_by_category": active_groups,
    }
