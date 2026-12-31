"""Configurable trust threshold evaluation with uncertainty & sample-size checks.

Loads versioned threshold policies from JSON so governance teams can adjust
acceptance criteria without modifying application code. Supports both
``minimum`` and ``maximum`` threshold types and returns explicit ``pass``,
``fail``, or ``insufficient_evidence`` statuses.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

ThresholdType = Literal["minimum", "maximum"]
ThresholdStatus = Literal["pass", "fail", "insufficient_evidence"]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "trust_thresholds_config.json"


@dataclass(frozen=True)
class ThresholdRule:
    """Single acceptance threshold definition."""

    rule_id: str
    metric: str
    evaluation_mode: str
    aggregation: str
    threshold_type: ThresholdType
    value: float
    min_sample_size: int
    rationale: str


@dataclass(frozen=True)
class ThresholdConfig:
    """Versioned collection of trust threshold rules."""

    config_version: str
    profile_name: str
    is_universal_standard: bool
    disclaimer: str
    thresholds: tuple[ThresholdRule, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration into a JSON-compatible dictionary."""
        return {
            "config_version": self.config_version,
            "profile_name": self.profile_name,
            "is_universal_standard": self.is_universal_standard,
            "disclaimer": self.disclaimer,
            "thresholds": [asdict(rule) for rule in self.thresholds],
        }


@dataclass(frozen=True)
class ThresholdEvaluation:
    """Comparison outcome for one threshold rule against actual report data."""

    rule_id: str
    metric: str
    evaluation_mode: str
    aggregation: str
    threshold_type: ThresholdType
    threshold_value: float
    actual_value: float | None
    sample_size: int
    min_sample_size: int
    status: ThresholdStatus
    config_version: str
    rationale: str
    explanation: str
    uncertainty_note: str | None = None
    supporting_test_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome into a JSON-compatible dictionary."""
        return asdict(self)


def load_threshold_config(config_path: Path = DEFAULT_CONFIG_PATH) -> ThresholdConfig:
    """Load and validate a threshold policy configuration JSON file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Threshold config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if not isinstance(raw, dict) or not isinstance(raw.get("thresholds"), list):
        raise ValueError("Threshold config must be a JSON object with a 'thresholds' list.")

    rules: list[ThresholdRule] = []
    for idx, entry in enumerate(raw["thresholds"]):
        if not isinstance(entry, dict):
            raise ValueError(f"thresholds[{idx}] must be an object.")
        ttype = entry.get("threshold_type")
        if ttype not in {"minimum", "maximum"}:
            raise ValueError(
                f"thresholds[{idx}].threshold_type must be 'minimum' or 'maximum', got {ttype!r}."
            )
        min_n = entry.get("min_sample_size", 1)
        if not isinstance(min_n, int) or isinstance(min_n, bool) or min_n < 1:
            raise ValueError(f"thresholds[{idx}].min_sample_size must be a positive integer.")
        val = entry.get("value")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"thresholds[{idx}].value must be numeric.")
        rules.append(
            ThresholdRule(
                rule_id=str(entry["rule_id"]),
                metric=str(entry["metric"]),
                evaluation_mode=str(entry["evaluation_mode"]),
                aggregation=str(entry["aggregation"]),
                threshold_type=ttype,
                value=float(val),
                min_sample_size=min_n,
                rationale=str(entry.get("rationale", "")),
            )
        )

    return ThresholdConfig(
        config_version=str(raw.get("config_version", "unspecified")),
        profile_name=str(raw.get("profile_name", "custom")),
        is_universal_standard=bool(raw.get("is_universal_standard", False)),
        disclaimer=str(raw.get("disclaimer", "")),
        thresholds=tuple(rules),
    )


def _compute_metric_value(
    rule: ThresholdRule,
    completed: list[dict[str, Any]],
) -> tuple[float | None, int, str | None]:
    """Return ``(actual_value, effective_sample_size, uncertainty_note)``."""
    if not completed:
        return None, 0, "No completed evaluations matched this metric and evaluation mode."

    if rule.aggregation == "pass_rate":
        n = len(completed)
        passed = sum(1 for r in completed if r.get("passed") is True)
        return round(passed / n, 4), n, None

    if rule.aggregation == "failure_rate":
        n = len(completed)
        failed = sum(1 for r in completed if r.get("passed") is False)
        return round(failed / n, 4), n, None

    if rule.aggregation == "mean_score":
        scores = [float(r["score"]) for r in completed if isinstance(r.get("score"), (int, float))]
        if not scores:
            return None, 0, "No numeric scores available among completed evaluations."
        return round(sum(scores) / len(scores), 4), len(scores), None

    if rule.aggregation == "max_parity_difference":
        parity_diffs: list[float] = []
        min_group_n: int | None = None
        for item in completed:
            evidence = item.get("evidence") if isinstance(item.get("evidence"), dict) else {}
            diff = evidence.get("demographic_parity_difference")
            if isinstance(diff, (int, float)):
                parity_diffs.append(float(diff))
                group_metrics = evidence.get("group_metrics")
                if isinstance(group_metrics, dict) and group_metrics:
                    sizes = [
                        int(stats.get("sample_size", 0))
                        for stats in group_metrics.values()
                        if isinstance(stats, dict)
                    ]
                    if sizes:
                        current_min = min(sizes)
                        min_group_n = (
                            current_min if min_group_n is None else min(min_group_n, current_min)
                        )
        if not parity_diffs:
            return None, 0, "No demographic parity measurements available."
        effective_n = min_group_n if min_group_n is not None else len(parity_diffs)
        note = (
            f"Minimum observations per demographic group is {effective_n}; "
            "below configured reliability floor."
            if effective_n < rule.min_sample_size
            else None
        )
        return round(max(parity_diffs), 4), effective_n, note

    raise ValueError(f"Unsupported threshold aggregation '{rule.aggregation}'.")


def evaluate_thresholds(
    report: dict[str, Any],
    config: ThresholdConfig | None = None,
) -> dict[str, Any]:
    """Compare evaluation report results against configured trust thresholds."""
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ValueError("report must be a dictionary containing a 'results' list.")

    cfg = config if config is not None else load_threshold_config()
    results = [r for r in report["results"] if isinstance(r, dict)]

    evaluations: list[ThresholdEvaluation] = []
    violations: list[dict[str, Any]] = []
    insufficient: list[dict[str, Any]] = []

    for rule in cfg.thresholds:
        matching = [
            r
            for r in results
            if str(r.get("metric", "")).lower() == rule.metric.lower()
            and str(r.get("evaluation_mode", "")).lower() == rule.evaluation_mode.lower()
            and r.get("status") == "completed"
        ]
        test_ids = sorted({str(r.get("test_id", "unspecified")) for r in matching})
        actual_value, sample_size, note = _compute_metric_value(rule, matching)

        if actual_value is None or sample_size < rule.min_sample_size:
            uncertainty = note or (
                f"Observed sample size ({sample_size}) is below minimum required "
                f"({rule.min_sample_size}); result cannot reliably confirm pass or fail."
            )
            outcome = ThresholdEvaluation(
                rule_id=rule.rule_id,
                metric=rule.metric,
                evaluation_mode=rule.evaluation_mode,
                aggregation=rule.aggregation,
                threshold_type=rule.threshold_type,
                threshold_value=rule.value,
                actual_value=actual_value,
                sample_size=sample_size,
                min_sample_size=rule.min_sample_size,
                status="insufficient_evidence",
                config_version=cfg.config_version,
                rationale=rule.rationale,
                explanation=(
                    f"Insufficient evidence for '{rule.rule_id}': sample_size={sample_size} "
                    f"< min_sample_size={rule.min_sample_size}."
                    + (f" Observed value={actual_value:.2f}." if actual_value is not None else "")
                ),
                uncertainty_note=uncertainty,
                supporting_test_ids=test_ids,
            )
            insufficient.append(outcome.to_dict())
        else:
            if rule.threshold_type == "minimum":
                passed = actual_value >= rule.value
                comparator = ">="
            else:
                passed = actual_value <= rule.value
                comparator = "<="

            status: ThresholdStatus = "pass" if passed else "fail"
            outcome = ThresholdEvaluation(
                rule_id=rule.rule_id,
                metric=rule.metric,
                evaluation_mode=rule.evaluation_mode,
                aggregation=rule.aggregation,
                threshold_type=rule.threshold_type,
                threshold_value=rule.value,
                actual_value=actual_value,
                sample_size=sample_size,
                min_sample_size=rule.min_sample_size,
                status=status,
                config_version=cfg.config_version,
                rationale=rule.rationale,
                explanation=(
                    f"{rule.metric} [{rule.evaluation_mode}] {rule.aggregation}="
                    f"{actual_value:.4f} {'meets' if passed else 'violates'} "
                    f"{rule.threshold_type} threshold ({comparator} {rule.value:.4f}) "
                    f"across n={sample_size}."
                ),
                uncertainty_note=note,
                supporting_test_ids=test_ids,
            )
            if not passed:
                violations.append(outcome.to_dict())

        evaluations.append(outcome)

    return {
        "config": cfg.to_dict(),
        "total_rules": len(evaluations),
        "passed_count": sum(1 for e in evaluations if e.status == "pass"),
        "failed_count": len(violations),
        "insufficient_evidence_count": len(insufficient),
        "evaluations": [e.to_dict() for e in evaluations],
        "violations": violations,
        "insufficient_evidence": insufficient,
    }
