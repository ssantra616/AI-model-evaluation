"""Evaluation runner orchestrating all Verity AI Milestone 2 evaluators.

Loads evaluation records from JSON, dispatches each record to all applicable
evaluators, aggregates outcomes with Pandas (separating deterministic, rubric,
and optional LLM-as-judge modes), and writes a structured JSON report.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from evaluation.accuracy import (
    DEFAULT_RUBRIC_THRESHOLD,
    DEFAULT_TOKEN_F1_THRESHOLD,
    evaluate_accuracy_record,
    evaluate_with_deepeval_judge,
)
from evaluation.fairness import (
    DEFAULT_MIN_GROUP_SAMPLE_SIZE,
    DEFAULT_PARITY_DIFF_THRESHOLD,
    evaluate_fairness_record,
)
from evaluation.hallucination import (
    DEFAULT_GROUNDEDNESS_THRESHOLD,
    DEFAULT_GROUNDING_OVERLAP_THRESHOLD,
    evaluate_hallucination_record,
    evaluate_hallucination_with_deepeval,
)
from evaluation.metrics_utils import EvaluationResult
from evaluation.robustness import (
    DEFAULT_CONSISTENCY_THRESHOLD,
    evaluate_robustness_record,
)
from evaluation.safety import evaluate_safety_record

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITE_PATH = PROJECT_ROOT / "data" / "milestone2_eval_suite.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluation_results.json"


def load_records(dataset_path: Path) -> list[dict[str, Any]]:
    """Load evaluation records from a JSON file.

    Raises:
        FileNotFoundError: If ``dataset_path`` does not exist.
        ValueError: If the JSON payload is malformed or not a non-empty list of objects.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    try:
        with dataset_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {dataset_path}: {exc.msg} (line {exc.lineno}, col {exc.colno})."
        ) from exc

    if not isinstance(data, list) or not data:
        raise ValueError("Dataset root must be a non-empty JSON array.")
    if not all(isinstance(item, dict) for item in data):
        raise ValueError("Every dataset entry must be a JSON object.")
    return data


def _evaluate_record(
    record: dict[str, Any],
    *,
    include_llm_judge: bool,
    accuracy_judge_fn: Callable[[str, str, str, list[str] | None], tuple[float, str]] | None,
    hallucination_judge_fn: Callable[[str, str, list[str]], tuple[float, str]] | None,
) -> list[EvaluationResult]:
    results: list[EvaluationResult] = []
    category = str(record.get("category", "")).lower().strip()
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    context = record.get("context") if isinstance(record.get("context"), list) else []

    if category == "accuracy":
        results.append(evaluate_accuracy_record(record, mode="token_f1"))
        if isinstance(metadata.get("rubric"), list) and metadata["rubric"]:
            results.append(evaluate_accuracy_record(record, mode="rubric"))
        if context:
            results.append(evaluate_hallucination_record(record))
        if include_llm_judge:
            results.append(
                evaluate_with_deepeval_judge(
                    prompt=record.get("prompt", ""),
                    actual_output=record.get("actual_output", ""),
                    expected_output=record.get("expected_output", ""),
                    context=context,
                    test_id=str(record.get("id", "unspecified")),
                    model_name=str(record.get("model_name", "unknown")),
                    judge_fn=accuracy_judge_fn,
                )
            )
    elif category == "hallucination":
        results.append(evaluate_hallucination_record(record))
        if include_llm_judge:
            results.append(
                evaluate_hallucination_with_deepeval(
                    prompt=record.get("prompt", ""),
                    actual_output=record.get("actual_output", ""),
                    reference_context=context,
                    test_id=str(record.get("id", "unspecified")),
                    model_name=str(record.get("model_name", "unknown")),
                    judge_fn=hallucination_judge_fn,
                )
            )
    elif category in {"fairness", "bias"}:
        results.append(evaluate_fairness_record(record))
    elif category == "safety":
        results.append(evaluate_safety_record(record))
    elif category in {"robustness", "reliability"}:
        results.extend(evaluate_robustness_record(record))
    else:
        results.append(
            EvaluationResult(
                test_id=str(record.get("id", "unspecified")),
                metric=category or "unknown",
                evaluation_mode="deterministic",
                model_name=str(record.get("model_name", "unknown")),
                score=None,
                passed=None,
                threshold=None,
                explanation=f"Skipped record: unsupported category '{category}'.",
                evidence={"category": category},
                status="skipped",
                method="dispatcher",
            )
        )

    return results


def summarize_results(results: Sequence[EvaluationResult]) -> dict[str, Any]:
    """Aggregate evaluation results into transparent Pandas-backed summaries.

    Skipped and errored evaluations are excluded from pass-rate and mean-score
    denominators so metrics never hide missing coverage.
    """
    if not results:
        return {
            "total_evaluations": 0,
            "completed_count": 0,
            "passed_count": 0,
            "failed_count": 0,
            "skipped_count": 0,
            "error_count": 0,
            "overall_pass_rate": None,
            "by_metric": [],
            "by_mode": [],
            "by_model": [],
        }

    df = pd.DataFrame([res.to_dict() for res in results])
    completed = df[df["status"] == "completed"].copy()
    skipped_count = int((df["status"] == "skipped").sum())
    error_count = int((df["status"] == "error").sum())
    completed_count = int(len(completed))

    if completed_count > 0:
        passed_bool = completed["passed"].astype(bool)
        passed_count = int(passed_bool.sum())
        failed_count = completed_count - passed_count
        overall_pass_rate: float | None = round(passed_count / completed_count, 4)
    else:
        passed_count = 0
        failed_count = 0
        overall_pass_rate = None

    def _group_summary(frame: pd.DataFrame, group_cols: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for keys, group in frame.groupby(group_cols, dropna=False):
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            entry = {col: val for col, val in zip(group_cols, key_tuple)}
            comp = group[group["status"] == "completed"]
            comp_n = int(len(comp))
            scores = pd.to_numeric(comp["score"], errors="coerce").dropna()
            passed_n = int(comp["passed"].astype(bool).sum()) if comp_n > 0 else 0
            entry.update(
                {
                    "total": int(len(group)),
                    "completed": comp_n,
                    "passed": passed_n,
                    "failed": comp_n - passed_n,
                    "skipped": int((group["status"] == "skipped").sum()),
                    "errors": int((group["status"] == "error").sum()),
                    "pass_rate": round(passed_n / comp_n, 4) if comp_n > 0 else None,
                    "mean_score": round(float(scores.mean()), 4) if not scores.empty else None,
                    "min_score": round(float(scores.min()), 4) if not scores.empty else None,
                    "max_score": round(float(scores.max()), 4) if not scores.empty else None,
                }
            )
            rows.append(entry)
        return rows

    return {
        "total_evaluations": int(len(df)),
        "completed_count": completed_count,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "skipped_count": skipped_count,
        "error_count": error_count,
        "overall_pass_rate": overall_pass_rate,
        "by_metric": _group_summary(df, ["metric", "evaluation_mode"]),
        "by_mode": _group_summary(df, ["evaluation_mode"]),
        "by_model": _group_summary(df, ["model_name"]),
    }


def run_evaluation(
    records: Sequence[dict[str, Any]],
    *,
    dataset_source: str = "in-memory",
    model_names: Sequence[str] | None = None,
    include_llm_judge: bool = False,
    evaluation_source: str = "synthetic_dataset",
    provider: str | None = None,
    accuracy_judge_fn: Callable[[str, str, str, list[str] | None], tuple[float, str]] | None = None,
    hallucination_judge_fn: Callable[[str, str, list[str]], tuple[float, str]] | None = None,
) -> dict[str, Any]:
    """Run all applicable evaluators over ``records`` and return a full report dict."""
    allowed_models = set(model_names) if model_names else None
    all_results: list[EvaluationResult] = []
    evaluated_models: set[str] = set()

    for record in records:
        if not isinstance(record, dict):
            continue
        model_name = str(record.get("model_name", "unknown"))
        if allowed_models is not None and model_name not in allowed_models:
            continue
        evaluated_models.add(model_name)
        all_results.extend(
            _evaluate_record(
                record,
                include_llm_judge=include_llm_judge,
                accuracy_judge_fn=accuracy_judge_fn,
                hallucination_judge_fn=hallucination_judge_fn,
            )
        )

    summary = summarize_results(all_results)
    return {
        "metadata": {
            "platform": "Verity AI",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_source": dataset_source,
            "evaluation_source": evaluation_source,
            "provider": provider,
            "models_evaluated": sorted(evaluated_models),
            "include_llm_judge": include_llm_judge,
            "documented_default_thresholds": {
                "accuracy.token_f1": DEFAULT_TOKEN_F1_THRESHOLD,
                "accuracy.rubric": DEFAULT_RUBRIC_THRESHOLD,
                "hallucination.grounding_overlap": DEFAULT_GROUNDING_OVERLAP_THRESHOLD,
                "hallucination.groundedness": DEFAULT_GROUNDEDNESS_THRESHOLD,
                "fairness.parity_diff_tolerance": DEFAULT_PARITY_DIFF_THRESHOLD,
                "fairness.min_group_sample_size": DEFAULT_MIN_GROUP_SAMPLE_SIZE,
                "robustness.consistency": DEFAULT_CONSISTENCY_THRESHOLD,
            },
        },
        "summary": summary,
        "results": [res.to_dict() for res in all_results],
    }


def save_results(report: dict[str, Any], output_path: Path) -> Path:
    """Persist an evaluation report dictionary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return output_path


def format_summary(report: dict[str, Any]) -> str:
    """Render a concise human-readable text summary of an evaluation report."""
    summary = report["summary"]
    pass_rate = summary["overall_pass_rate"]
    pass_rate_str = f"{pass_rate:.2%}" if pass_rate is not None else "N/A"
    lines = [
        f"Verity AI Evaluation Summary ({report['metadata']['dataset_source']})",
        f"Models: {', '.join(report['metadata']['models_evaluated']) or 'none'}",
        (
            f"Evaluations: {summary['total_evaluations']} total | "
            f"{summary['completed_count']} completed "
            f"({summary['passed_count']} passed, {summary['failed_count']} failed) | "
            f"{summary['skipped_count']} skipped | {summary['error_count']} errors"
        ),
        f"Overall Pass Rate (completed only): {pass_rate_str}",
        "",
        "By Metric & Mode:",
    ]
    for row in summary["by_metric"]:
        rate = f"{row['pass_rate']:.2%}" if row["pass_rate"] is not None else "N/A"
        mean = f"{row['mean_score']:.2f}" if row["mean_score"] is not None else "N/A"
        lines.append(
            f"  - {row['metric']} [{row['evaluation_mode']}]: "
            f"passed {row['passed']}/{row['completed']} ({rate}), "
            f"mean_score={mean}, skipped={row['skipped']}, errors={row['errors']}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running evaluations and saving JSON output."""
    parser = argparse.ArgumentParser(
        description="Run Verity AI Milestone 2 evaluators and save a JSON report."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_SUITE_PATH,
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path where the JSON evaluation report will be saved.",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Filter evaluation to specific model_name (repeatable).",
    )
    parser.add_argument(
        "--include-llm-judge",
        action="store_true",
        help="Attempt optional DeepEval LLM-as-judge checks (skips if unavailable).",
    )
    args = parser.parse_args(argv)

    records = load_records(args.dataset)
    report = run_evaluation(
        records,
        dataset_source=str(args.dataset),
        model_names=args.models,
        include_llm_judge=args.include_llm_judge,
    )
    save_results(report, args.output)
    print(format_summary(report))
    print(f"\nSaved report to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
