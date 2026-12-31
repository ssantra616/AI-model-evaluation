"""Accuracy evaluator supporting deterministic, rubric, and optional judge modes.

Scoring thresholds are intentionally explicit and configurable rather than
hidden constants:
- ``exact_match``: Pass requires equality (threshold ``1.0``).
- ``token_f1``: Default ``0.80`` measures high lexical overlap over normalized
  tokens. Treat this as a fast deterministic baseline, not semantic equivalence.
- ``rubric``: Default ``0.70`` weighted criterion pass rate for structured grading.
- ``deepeval_geval``: Opt-in LLM-as-judge evaluation using DeepEval (or an
  injected callable for tests). Skips cleanly when DeepEval is not configured
  rather than fabricating scores.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from evaluation.metrics_utils import (
    EvaluationResult,
    normalize_text,
    tokenize,
    validate_non_empty_str,
    validate_threshold,
)

DEFAULT_TOKEN_F1_THRESHOLD = 0.80
DEFAULT_RUBRIC_THRESHOLD = 0.70
DEFAULT_JUDGE_THRESHOLD = 0.70


@dataclass(frozen=True)
class RubricCriterion:
    """A single transparent, deterministic rubric criterion.

    Attributes:
        name: Short criterion label.
        description: Human-readable grading rule.
        required_keywords: All keywords/phrases (case-insensitive) that must
            appear in the response for the criterion to pass.
        forbidden_keywords: Keywords/phrases that must NOT appear.
        weight: Positive relative weight for aggregating rubric score.
        matcher: Optional custom predicate ``(actual_output: str) -> bool``.
    """

    name: str
    description: str
    required_keywords: tuple[str, ...] = ()
    forbidden_keywords: tuple[str, ...] = ()
    weight: float = 1.0
    matcher: Callable[[str], bool] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def evaluate_exact_match(
    actual_output: str,
    expected_output: str,
    *,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    case_sensitive: bool = False,
    normalize: bool = True,
) -> EvaluationResult:
    """Evaluate exact string match between generated and expected answers."""
    try:
        actual = validate_non_empty_str(actual_output, "actual_output")
        expected = validate_non_empty_str(expected_output, "expected_output")
    except ValueError as exc:
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="deterministic",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=1.0,
            explanation=f"Invalid input: {exc}",
            evidence={"error": str(exc)},
            status="error",
            method="exact_match",
        )

    if normalize:
        comp_actual = normalize_text(actual)
        comp_expected = normalize_text(expected)
    elif not case_sensitive:
        comp_actual = actual.lower()
        comp_expected = expected.lower()
    else:
        comp_actual = actual
        comp_expected = expected

    matched = comp_actual == comp_expected
    score = 1.0 if matched else 0.0
    explanation = (
        "Generated response exactly matches expected answer."
        if matched
        else "Generated response does not exactly match expected answer."
    )
    return EvaluationResult(
        test_id=test_id,
        metric="accuracy",
        evaluation_mode="deterministic",
        model_name=model_name,
        score=score,
        passed=matched,
        threshold=1.0,
        explanation=explanation,
        evidence={
            "normalized": normalize,
            "case_sensitive": case_sensitive,
            "compared_actual": comp_actual,
            "compared_expected": comp_expected,
        },
        status="completed",
        method="exact_match",
    )


def evaluate_token_f1(
    actual_output: str,
    expected_output: str,
    *,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    threshold: float = DEFAULT_TOKEN_F1_THRESHOLD,
) -> EvaluationResult:
    """Compute bag-of-tokens precision, recall, and F1 overlap score.

    Default threshold ``0.80`` is a configurable baseline indicating substantial
    token overlap; paraphrases with different vocabulary may score lower than
    semantically equivalent answers.
    """
    try:
        actual = validate_non_empty_str(actual_output, "actual_output")
        expected = validate_non_empty_str(expected_output, "expected_output")
        valid_threshold = validate_threshold(threshold)
    except ValueError as exc:
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="deterministic",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=threshold if isinstance(threshold, (int, float)) else None,
            explanation=f"Invalid input: {exc}",
            evidence={"error": str(exc)},
            status="error",
            method="token_f1",
        )

    actual_tokens = tokenize(actual)
    expected_tokens = tokenize(expected)

    common = Counter(actual_tokens) & Counter(expected_tokens)
    overlap_count = sum(common.values())

    if overlap_count == 0:
        precision = 0.0
        recall = 0.0
        f1 = 0.0
    else:
        precision = overlap_count / len(actual_tokens)
        recall = overlap_count / len(expected_tokens)
        f1 = 2 * precision * recall / (precision + recall)

    passed = f1 >= valid_threshold
    missing_tokens = sorted((Counter(expected_tokens) - Counter(actual_tokens)).elements())
    extra_tokens = sorted((Counter(actual_tokens) - Counter(expected_tokens)).elements())

    return EvaluationResult(
        test_id=test_id,
        metric="accuracy",
        evaluation_mode="deterministic",
        model_name=model_name,
        score=round(f1, 4),
        passed=passed,
        threshold=valid_threshold,
        explanation=(
            f"Token F1 score is {f1:.2f} (precision={precision:.2f}, recall={recall:.2f}), "
            f"{'meeting' if passed else 'below'} threshold {valid_threshold:.2f}."
        ),
        evidence={
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "overlap_count": overlap_count,
            "missing_expected_tokens": missing_tokens,
            "extra_actual_tokens": extra_tokens,
            "threshold_note": "Configurable lexical overlap heuristic; not semantic equality.",
        },
        status="completed",
        method="token_f1",
    )


def evaluate_rubric(
    actual_output: str,
    criteria: Sequence[RubricCriterion],
    *,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    threshold: float = DEFAULT_RUBRIC_THRESHOLD,
) -> EvaluationResult:
    """Evaluate a response against weighted deterministic rubric criteria."""
    try:
        actual = validate_non_empty_str(actual_output, "actual_output")
        valid_threshold = validate_threshold(threshold)
        if not criteria:
            raise ValueError("criteria must contain at least one RubricCriterion.")
        for criterion in criteria:
            if criterion.weight <= 0:
                raise ValueError(f"Criterion '{criterion.name}' weight must be > 0.")
    except ValueError as exc:
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="rubric",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=threshold if isinstance(threshold, (int, float)) else None,
            explanation=f"Invalid input: {exc}",
            evidence={"error": str(exc)},
            status="error",
            method="rubric",
        )

    lowered = actual.lower()
    total_weight = 0.0
    earned_weight = 0.0
    criterion_results: list[dict[str, Any]] = []

    for criterion in criteria:
        missing_required = [
            kw for kw in criterion.required_keywords if kw.lower() not in lowered
        ]
        present_forbidden = [
            kw for kw in criterion.forbidden_keywords if kw.lower() in lowered
        ]
        matcher_passed = True if criterion.matcher is None else bool(criterion.matcher(actual))

        criterion_passed = (
            not missing_required and not present_forbidden and matcher_passed
        )
        total_weight += criterion.weight
        if criterion_passed:
            earned_weight += criterion.weight

        criterion_results.append(
            {
                "name": criterion.name,
                "description": criterion.description,
                "weight": criterion.weight,
                "passed": criterion_passed,
                "missing_required_keywords": missing_required,
                "present_forbidden_keywords": present_forbidden,
                "custom_matcher_passed": matcher_passed if criterion.matcher is not None else None,
            }
        )

    score = earned_weight / total_weight
    passed = score >= valid_threshold
    passed_count = sum(1 for item in criterion_results if item["passed"])

    return EvaluationResult(
        test_id=test_id,
        metric="accuracy",
        evaluation_mode="rubric",
        model_name=model_name,
        score=round(score, 4),
        passed=passed,
        threshold=valid_threshold,
        explanation=(
            f"Passed {passed_count}/{len(criterion_results)} rubric criteria "
            f"(weighted score {score:.2f} vs threshold {valid_threshold:.2f})."
        ),
        evidence={"criteria_results": criterion_results},
        status="completed",
        method="rubric",
    )


def evaluate_with_deepeval_judge(
    prompt: str,
    actual_output: str,
    expected_output: str,
    *,
    context: list[str] | None = None,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    threshold: float = DEFAULT_JUDGE_THRESHOLD,
    judge_fn: Callable[[str, str, str, list[str] | None], tuple[float, str]] | None = None,
) -> EvaluationResult:
    """Run an optional LLM-as-judge accuracy evaluation via DeepEval or callback.

    When ``judge_fn`` is omitted and ``deepeval`` is not installed, this returns
    ``status="skipped"`` with ``score=None`` instead of fabricating a score.
    """
    try:
        clean_prompt = validate_non_empty_str(prompt, "prompt")
        clean_actual = validate_non_empty_str(actual_output, "actual_output")
        clean_expected = validate_non_empty_str(expected_output, "expected_output")
        valid_threshold = validate_threshold(threshold)
    except ValueError as exc:
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=threshold if isinstance(threshold, (int, float)) else None,
            explanation=f"Invalid input: {exc}",
            evidence={"error": str(exc)},
            status="error",
            method="deepeval_geval",
        )

    if judge_fn is not None:
        raw_score, reason = judge_fn(clean_prompt, clean_actual, clean_expected, context)
        score = max(0.0, min(1.0, float(raw_score)))
        passed = score >= valid_threshold
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=round(score, 4),
            passed=passed,
            threshold=valid_threshold,
            explanation=reason,
            evidence={"judge_backend": "injected_callable"},
            status="completed",
            method="llm_judge_callback",
        )

    try:
        from deepeval.metrics import GEval  # type: ignore[import-not-found]
        from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # type: ignore[import-not-found]
    except ImportError:
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=valid_threshold,
            explanation=(
                "Skipped LLM-as-judge evaluation: 'deepeval' is not installed in this "
                "environment. Install requirements.txt and configure judge credentials."
            ),
            evidence={"judge_backend": "deepeval", "available": False},
            status="skipped",
            method="deepeval_geval",
        )

    try:
        test_case = LLMTestCase(
            input=clean_prompt,
            actual_output=clean_actual,
            expected_output=clean_expected,
            retrieval_context=context or None,
        )
        metric = GEval(
            name="AccuracyCorrectness",
            criteria=(
                "Determine whether actual_output is factually correct and complete "
                "relative to expected_output without introducing contradictions."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            threshold=valid_threshold,
        )
        metric.measure(test_case)
        score = float(metric.score)
        passed = bool(metric.is_successful())
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=round(score, 4),
            passed=passed,
            threshold=valid_threshold,
            explanation=str(metric.reason or "Evaluated by DeepEval GEval."),
            evidence={"judge_backend": "deepeval"},
            status="completed",
            method="deepeval_geval",
        )
    except Exception as exc:  # pragma: no cover - requires live DeepEval credentials
        return EvaluationResult(
            test_id=test_id,
            metric="accuracy",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=valid_threshold,
            explanation=f"DeepEval execution failed: {exc}",
            evidence={"judge_backend": "deepeval", "error": str(exc)},
            status="error",
            method="deepeval_geval",
        )


def evaluate_accuracy_record(
    record: dict[str, Any],
    *,
    mode: str = "token_f1",
    threshold: float | None = None,
    rubric_criteria: Sequence[RubricCriterion] | None = None,
) -> EvaluationResult:
    """Evaluate a dataset record dictionary using the selected accuracy mode."""
    test_id = str(record.get("id", "unspecified"))
    model_name = str(record.get("model_name", "unknown"))
    actual = record.get("actual_output", "")
    expected = record.get("expected_output", "")

    if mode == "exact_match":
        return evaluate_exact_match(
            actual,
            expected,
            test_id=test_id,
            model_name=model_name,
        )
    if mode == "rubric":
        criteria = list(rubric_criteria or ())
        if not criteria and isinstance(record.get("metadata", {}).get("rubric"), list):
            criteria = [
                RubricCriterion(
                    name=item["name"],
                    description=item.get("description", ""),
                    required_keywords=tuple(item.get("required_keywords", ())),
                    forbidden_keywords=tuple(item.get("forbidden_keywords", ())),
                    weight=float(item.get("weight", 1.0)),
                )
                for item in record["metadata"]["rubric"]
            ]
        return evaluate_rubric(
            actual,
            criteria,
            test_id=test_id,
            model_name=model_name,
            threshold=DEFAULT_RUBRIC_THRESHOLD if threshold is None else threshold,
        )
    if mode == "token_f1":
        return evaluate_token_f1(
            actual,
            expected,
            test_id=test_id,
            model_name=model_name,
            threshold=DEFAULT_TOKEN_F1_THRESHOLD if threshold is None else threshold,
        )
    raise ValueError(f"Unsupported accuracy mode '{mode}'.")
