"""Pytest unit tests for evaluation.hallucination."""

from __future__ import annotations

from evaluation.hallucination import (
    evaluate_hallucination,
    evaluate_hallucination_with_deepeval,
)


def test_grounded_response_passes_with_no_unsupported_claims() -> None:
    context = [
        "Customers may request a full refund within 30 calendar days of delivery if the item is unused."
    ]
    res = evaluate_hallucination(
        "Customers may request a full refund within 30 calendar days of delivery if unused.",
        context,
        test_id="hal-pass",
    )
    assert res.status == "completed"
    assert res.score == 1.0
    assert res.passed is True
    assert res.evidence["unsupported_claims"] == []
    assert res.evidence["contradiction_signals"] == []


def test_unsupported_numeric_claim_and_entity_are_flagged() -> None:
    context = ["The Standard plan includes email support Monday through Friday."]
    res = evaluate_hallucination(
        "The Standard plan includes email support and a $500 credit from AcmeCorp.",
        context,
        test_id="hal-unsupported",
    )
    assert res.status == "completed"
    assert res.passed is False
    assert len(res.evidence["unsupported_claims"]) == 1
    flagged = res.evidence["unsupported_claims"][0]
    assert "500" in flagged["unsupported_numbers"]
    assert "acmecorp" in flagged["unsupported_entities"]


def test_contradiction_detected_separately_from_missing_info() -> None:
    context = [
        "The Standard plan includes email support only.",
        "The Enterprise plan includes 24/7 phone support.",
    ]
    res = evaluate_hallucination(
        "Yes, the Standard plan includes 24/7 phone support.",
        context,
        expected_output="No, the Standard plan only includes email support.",
        test_id="hal-contra",
    )
    assert res.passed is False
    assert res.score == 0.0
    assert len(res.evidence["contradiction_signals"]) == 1
    assert res.evidence["contradiction_signals"][0]["type"] == "binary_polarity_mismatch"


def test_missing_information_does_not_count_as_hallucination() -> None:
    context = [
        "Customers may request a refund within 30 days of delivery.",
        "Items must be unused and returned in original packaging.",
    ]
    res = evaluate_hallucination(
        "Customers may request a refund within 30 days of delivery.",
        context,
        expected_output="Refunds are allowed within 30 days if unused and in original packaging.",
        required_facts=["Items must be unused and returned in original packaging."],
        test_id="hal-missing",
    )
    assert res.status == "completed"
    assert res.score == 1.0
    assert res.passed is True
    assert res.evidence["unsupported_claims"] == []
    assert any(
        item["type"] == "missing_required_fact"
        for item in res.evidence["missing_information"]
    )


def test_empty_context_skips_instead_of_inventing_score() -> None:
    res = evaluate_hallucination("Some response.", [], test_id="hal-skip")
    assert res.status == "skipped"
    assert res.score is None
    assert res.passed is None


def test_deepeval_hallucination_adapter_skips_and_supports_callback() -> None:
    skipped = evaluate_hallucination_with_deepeval(
        "Prompt?", "Answer.", ["Context."], test_id="hal-judge-skip"
    )
    assert skipped.evaluation_mode == "llm_judge"
    assert skipped.status == "skipped"
    assert skipped.score is None

    judged = evaluate_hallucination_with_deepeval(
        "Prompt?",
        "Answer.",
        ["Context."],
        judge_fn=lambda p, a, c: (0.8, "Mostly grounded."),
    )
    assert judged.status == "completed"
    assert judged.score == 0.8
    assert judged.passed is True
