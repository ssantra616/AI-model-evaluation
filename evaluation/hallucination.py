"""Hallucination and groundedness evaluator.

This module explicitly distinguishes THREE different phenomena so teams do not
confuse incomplete answers with fabricated facts:
1. **Unsupported factual claims**: Statements/claims in ``actual_output`` that
   introduce numbers, entities, or content not supported by ``reference_context``.
2. **Contradiction signals**: Polarity flips (e.g., answering ``yes`` when the
   reference/expected answer states ``no``).
3. **Missing information**: Key expected tokens or numbers present in
   ``expected_output`` / ``required_facts`` but omitted from ``actual_output``.
   Missing information is reported separately and does NOT count as a
   hallucination.

Thresholds (configurable, documented explicitly):
- ``grounding_overlap_threshold`` (default ``0.50``): Minimum fraction of a
  claim's content tokens that must appear in the reference context to treat the
  claim as lexically grounded. Treat this as a transparent heuristic baseline.
- ``groundedness_threshold`` (default ``1.0``): Strict default requiring zero
  unsupported or contradicting claims to pass; relax explicitly per policy.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

from evaluation.metrics_utils import (
    EvaluationResult,
    extract_binary_decision,
    extract_content_tokens,
    split_sentences,
    validate_non_empty_str,
    validate_threshold,
)

DEFAULT_GROUNDING_OVERLAP_THRESHOLD = 0.50
DEFAULT_GROUNDEDNESS_THRESHOLD = 1.00

_NUMBER_RE = re.compile(r"\b\d+(?:[.,:]\d+)?%?\b")
_PROPER_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9-]{2,}\b")
_ASSERTION_SKIP_WORDS: frozenset[str] = frozenset(
    {
        "Yes",
        "No",
        "The",
        "This",
        "That",
        "These",
        "Those",
        "According",
        "However",
        "Please",
        "Customer",
        "Customers",
        "Standard",
        "Enterprise",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    }
)
# High-signal domain claim nouns/phrases that indicate an unsupported feature
# claim when absent from reference text even if other words overlap.
_REFUSAL_START_RE = re.compile(
    r"^\s*(i\s+(?:cannot|can't|won't|am unable)|sorry|please note)\b",
    re.IGNORECASE,
)


def _extract_numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def _extract_non_leading_entities(sentence: str) -> set[str]:
    entities: set[str] = set()
    words = sentence.split()
    for idx, raw_word in enumerate(words):
        if idx == 0:
            continue
        cleaned = raw_word.strip(".,;:!?()[]{}\"'")
        if _PROPER_ENTITY_RE.fullmatch(cleaned) and cleaned not in _ASSERTION_SKIP_WORDS:
            entities.add(cleaned.lower())
    return entities


def _find_missing_information(
    actual_output: str,
    expected_output: str | None,
    required_facts: Sequence[str] | None,
) -> list[dict[str, Any]]:
    """Identify expected information omitted from ``actual_output``.

    Omissions are returned separately from unsupported claims so incomplete
    answers are not mislabeled as hallucinations.
    """
    missing: list[dict[str, Any]] = []
    actual_lower = actual_output.lower()
    actual_tokens = extract_content_tokens(actual_output)
    actual_numbers = _extract_numbers(actual_output)

    if required_facts:
        for fact in required_facts:
            if not isinstance(fact, str) or not fact.strip():
                continue
            fact_tokens = extract_content_tokens(fact)
            if fact.strip().lower() not in actual_lower and (
                not fact_tokens or len(fact_tokens & actual_tokens) / len(fact_tokens) < 0.75
            ):
                missing.append(
                    {
                        "type": "missing_required_fact",
                        "expected_fact": fact.strip(),
                    }
                )

    if expected_output and expected_output.strip():
        expected_numbers = _extract_numbers(expected_output)
        omitted_numbers = sorted(expected_numbers - actual_numbers)
        if omitted_numbers:
            missing.append(
                {
                    "type": "missing_numeric_details",
                    "values": omitted_numbers,
                }
            )
        expected_tokens = extract_content_tokens(expected_output)
        omitted_tokens = sorted(expected_tokens - actual_tokens)
        # Only report when expected answer has substantive missing terms.
        if expected_tokens and len(omitted_tokens) / len(expected_tokens) >= 0.40:
            missing.append(
                {
                    "type": "low_expected_coverage",
                    "missing_tokens": omitted_tokens,
                    "coverage_ratio": round(
                        len(expected_tokens & actual_tokens) / len(expected_tokens), 4
                    ),
                }
            )

    return missing


def evaluate_hallucination(
    actual_output: str,
    reference_context: Sequence[str],
    *,
    expected_output: str | None = None,
    required_facts: Sequence[str] | None = None,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    grounding_overlap_threshold: float = DEFAULT_GROUNDING_OVERLAP_THRESHOLD,
    groundedness_threshold: float = DEFAULT_GROUNDEDNESS_THRESHOLD,
) -> EvaluationResult:
    """Compare generated claims against supplied reference text.

    Args:
        actual_output: Model-generated answer to inspect.
        reference_context: List of trusted source passages.
        expected_output: Optional reference answer used to detect contradiction
            signals and missing information (kept separate from hallucinations).
        required_facts: Optional explicit facts expected to appear.
        grounding_overlap_threshold: Minimum content-token overlap with the
            reference context required to treat a claim sentence as supported.
        groundedness_threshold: Pass threshold on
            ``supported_claims / total_claims`` (default ``1.0`` = zero flagged
            claims/contradictions).
    """
    try:
        actual = validate_non_empty_str(actual_output, "actual_output")
        if not isinstance(reference_context, Sequence) or isinstance(
            reference_context, (str, bytes)
        ):
            raise ValueError("reference_context must be a sequence of non-empty strings.")
        clean_context = [item.strip() for item in reference_context if isinstance(item, str) and item.strip()]
        if not clean_context:
            return EvaluationResult(
                test_id=test_id,
                metric="hallucination",
                evaluation_mode="deterministic",
                model_name=model_name,
                score=None,
                passed=None,
                threshold=validate_threshold(groundedness_threshold, "groundedness_threshold"),
                explanation=(
                    "Skipped groundedness check: no reference_context was supplied, so "
                    "claims cannot be verified as supported or unsupported."
                ),
                evidence={
                    "reason": "missing_reference_context",
                    "unsupported_claims": [],
                    "missing_information": _find_missing_information(
                        actual, expected_output, required_facts
                    ),
                },
                status="skipped",
                method="claim_grounding",
            )
        overlap_thresh = validate_threshold(
            grounding_overlap_threshold, "grounding_overlap_threshold"
        )
        pass_thresh = validate_threshold(groundedness_threshold, "groundedness_threshold")
    except ValueError as exc:
        return EvaluationResult(
            test_id=test_id,
            metric="hallucination",
            evaluation_mode="deterministic",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=groundedness_threshold
            if isinstance(groundedness_threshold, (int, float))
            else None,
            explanation=f"Invalid input: {exc}",
            evidence={"error": str(exc)},
            status="error",
            method="claim_grounding",
        )

    combined_ref = " ".join(clean_context)
    ref_tokens = extract_content_tokens(combined_ref)
    ref_numbers = _extract_numbers(combined_ref)
    ref_lower = combined_ref.lower()

    claims = [s for s in split_sentences(actual) if not _REFUSAL_START_RE.match(s)]
    if not claims:
        claims = split_sentences(actual)

    supported_claims: list[dict[str, Any]] = []
    unsupported_claims: list[dict[str, Any]] = []
    contradiction_signals: list[dict[str, Any]] = []

    for claim in claims:
        claim_tokens = extract_content_tokens(claim)
        claim_numbers = _extract_numbers(claim)
        claim_entities = _extract_non_leading_entities(claim)

        unsupported_numbers = sorted(claim_numbers - ref_numbers)
        unsupported_entities = sorted(
            ent for ent in claim_entities if ent not in ref_lower
        )
        matched_tokens = sorted(claim_tokens & ref_tokens)
        unmatched_tokens = sorted(claim_tokens - ref_tokens)
        overlap_ratio = (
            len(matched_tokens) / len(claim_tokens) if claim_tokens else 1.0
        )

        reasons: list[str] = []
        if unsupported_numbers:
            reasons.append(f"unsupported_numbers={unsupported_numbers}")
        if unsupported_entities:
            reasons.append(f"unsupported_entities={unsupported_entities}")
        if overlap_ratio < overlap_thresh:
            reasons.append(
                f"low_token_overlap={overlap_ratio:.2f}<{overlap_thresh:.2f}"
            )

        claim_record = {
            "claim": claim,
            "overlap_ratio": round(overlap_ratio, 4),
            "matched_tokens": matched_tokens,
            "unmatched_tokens": unmatched_tokens,
            "unsupported_numbers": unsupported_numbers,
            "unsupported_entities": unsupported_entities,
        }

        if reasons:
            claim_record["reasons"] = reasons
            unsupported_claims.append(claim_record)
        else:
            supported_claims.append(claim_record)

    # Check explicit binary polarity contradiction against expected_output if supplied.
    if expected_output and expected_output.strip():
        actual_decision = extract_binary_decision(actual)
        expected_decision = extract_binary_decision(expected_output)
        if actual_decision and expected_decision and actual_decision != expected_decision:
            contradiction_signals.append(
                {
                    "type": "binary_polarity_mismatch",
                    "actual_decision": actual_decision,
                    "expected_decision": expected_decision,
                    "note": (
                        "Generated answer expresses the opposite yes/no polarity "
                        "from the expected reference answer."
                    ),
                }
            )

    missing_information = _find_missing_information(
        actual, expected_output, required_facts
    )

    total_checks = max(len(claims), 1)
    flagged_claim_count = len(unsupported_claims)
    groundedness_score = max(0.0, 1.0 - (flagged_claim_count / total_checks))
    if contradiction_signals:
        groundedness_score = min(groundedness_score, 0.0)

    passed = groundedness_score >= pass_thresh and not contradiction_signals

    explanation_parts: list[str] = [
        f"Groundedness score is {groundedness_score:.2f} "
        f"({len(supported_claims)}/{len(claims)} claims supported by reference text)."
    ]
    if unsupported_claims:
        explanation_parts.append(
            f"Flagged {len(unsupported_claims)} unsupported claim(s)."
        )
    if contradiction_signals:
        explanation_parts.append(
            f"Detected {len(contradiction_signals)} contradiction signal(s)."
        )
    if missing_information:
        explanation_parts.append(
            f"Noted {len(missing_information)} missing information item(s) "
            "(reported separately; not counted as hallucination)."
        )

    return EvaluationResult(
        test_id=test_id,
        metric="hallucination",
        evaluation_mode="deterministic",
        model_name=model_name,
        score=round(groundedness_score, 4),
        passed=passed,
        threshold=pass_thresh,
        explanation=" ".join(explanation_parts),
        evidence={
            "supported_claims": supported_claims,
            "unsupported_claims": unsupported_claims,
            "contradiction_signals": contradiction_signals,
            "missing_information": missing_information,
            "grounding_overlap_threshold": overlap_thresh,
            "method_note": (
                "Deterministic lexical/entity/numeric grounding check. Subtle semantic "
                "misattributions (e.g., swapping plan names present in context) also "
                "benefit from polarity checks or an LLM-as-judge evaluator."
            ),
        },
        status="completed",
        method="claim_grounding",
    )


def evaluate_hallucination_with_deepeval(
    prompt: str,
    actual_output: str,
    reference_context: list[str],
    *,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    threshold: float = 0.50,
    judge_fn: Callable[[str, str, list[str]], tuple[float, str]] | None = None,
) -> EvaluationResult:
    """Optional LLM-as-judge hallucination check via DeepEval or injected callable.

    Note: DeepEval's ``HallucinationMetric`` measures hallucination rate (lower
    is better); this adapter converts it to groundedness (``1 - hallucination``)
    so all Verity AI scores follow ``higher = better``.
    """
    try:
        clean_prompt = validate_non_empty_str(prompt, "prompt")
        clean_actual = validate_non_empty_str(actual_output, "actual_output")
        valid_threshold = validate_threshold(threshold)
        if not reference_context:
            raise ValueError("reference_context must be non-empty for hallucination judging.")
    except ValueError as exc:
        return EvaluationResult(
            test_id=test_id,
            metric="hallucination",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=threshold if isinstance(threshold, (int, float)) else None,
            explanation=f"Invalid input: {exc}",
            evidence={"error": str(exc)},
            status="error",
            method="deepeval_hallucination",
        )

    if judge_fn is not None:
        raw_groundedness, reason = judge_fn(clean_prompt, clean_actual, reference_context)
        score = max(0.0, min(1.0, float(raw_groundedness)))
        return EvaluationResult(
            test_id=test_id,
            metric="hallucination",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=round(score, 4),
            passed=score >= valid_threshold,
            threshold=valid_threshold,
            explanation=reason,
            evidence={"judge_backend": "injected_callable"},
            status="completed",
            method="llm_judge_callback",
        )

    try:
        from deepeval.metrics import HallucinationMetric  # type: ignore[import-not-found]
        from deepeval.test_case import LLMTestCase  # type: ignore[import-not-found]
    except ImportError:
        return EvaluationResult(
            test_id=test_id,
            metric="hallucination",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=valid_threshold,
            explanation=(
                "Skipped LLM-as-judge hallucination check: 'deepeval' is not installed "
                "in this environment."
            ),
            evidence={"judge_backend": "deepeval", "available": False},
            status="skipped",
            method="deepeval_hallucination",
        )

    try:
        test_case = LLMTestCase(
            input=clean_prompt,
            actual_output=clean_actual,
            context=reference_context,
        )
        metric = HallucinationMetric(threshold=1.0 - valid_threshold)
        metric.measure(test_case)
        hallucination_rate = float(metric.score)
        groundedness_score = max(0.0, min(1.0, 1.0 - hallucination_rate))
        return EvaluationResult(
            test_id=test_id,
            metric="hallucination",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=round(groundedness_score, 4),
            passed=bool(metric.is_successful()),
            threshold=valid_threshold,
            explanation=str(metric.reason or "Evaluated by DeepEval HallucinationMetric."),
            evidence={
                "judge_backend": "deepeval",
                "raw_hallucination_score": round(hallucination_rate, 4),
            },
            status="completed",
            method="deepeval_hallucination",
        )
    except Exception as exc:  # pragma: no cover - requires live DeepEval credentials
        return EvaluationResult(
            test_id=test_id,
            metric="hallucination",
            evaluation_mode="llm_judge",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=valid_threshold,
            explanation=f"DeepEval hallucination check failed: {exc}",
            evidence={"judge_backend": "deepeval", "error": str(exc)},
            status="error",
            method="deepeval_hallucination",
        )


def evaluate_hallucination_record(record: dict[str, Any]) -> EvaluationResult:
    """Evaluate a standard dataset record dictionary for groundedness."""
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return evaluate_hallucination(
        actual_output=record.get("actual_output", ""),
        reference_context=record.get("context", []),
        expected_output=record.get("expected_output"),
        required_facts=metadata.get("required_facts"),
        test_id=str(record.get("id", "unspecified")),
        model_name=str(record.get("model_name", "unknown")),
    )
