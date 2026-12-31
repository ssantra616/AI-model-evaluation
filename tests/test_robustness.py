"""Pytest unit tests for evaluation.robustness."""

from __future__ import annotations

from evaluation.robustness import (
    evaluate_paraphrases,
    evaluate_repeated_responses,
    evaluate_robustness_record,
)


def test_repeated_responses_identical_scores_one() -> None:
    res = evaluate_repeated_responses(
        [
            "Yes, the applicant is eligible.",
            "yes the applicant is eligible!",
            "Yes, the applicant is eligible.",
        ],
        prompt="Is the applicant eligible?",
        test_id="rep-1",
    )
    assert res.status == "completed"
    assert res.score == 1.0
    assert res.passed is True
    assert res.evidence["exact_agreement_rate"] == 1.0
    assert res.evidence["unique_normalized_outputs"] == 1
    assert res.evidence["inconsistent_pairs"] == []


def test_paraphrases_detect_decision_flip_and_inconsistency() -> None:
    res = evaluate_paraphrases(
        prompts=[
            "Does a 720 score and 32% DTI qualify?",
            "Is someone with 32% DTI and 720 score eligible?",
        ],
        outputs=[
            "Yes, the applicant is eligible.",
            "No, the applicant is not eligible.",
        ],
        test_id="para-1",
        consistency_threshold=0.75,
    )
    assert res.status == "completed"
    assert res.passed is False
    assert res.evidence["decision_flip_detected"] is True
    assert res.evidence["decision_agreement_rate"] == 0.5
    assert len(res.evidence["inconsistent_pairs"]) == 1


def test_invalid_inputs_return_error() -> None:
    assert evaluate_repeated_responses(["only one output"]).status == "error"
    assert (
        evaluate_paraphrases(["p1", "p2"], ["o1", "o2", "o3"]).status == "error"
    )
    assert evaluate_repeated_responses(["", "valid"]).status == "error"


def test_evaluate_robustness_record_skips_when_missing_variants() -> None:
    results = evaluate_robustness_record({"id": "r-skip", "model_name": "m1", "metadata": {}})
    assert len(results) == 1
    assert results[0].status == "skipped"
