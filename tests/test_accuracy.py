"""Pytest unit tests for evaluation.accuracy."""

from __future__ import annotations

from evaluation.accuracy import (
    RubricCriterion,
    evaluate_accuracy_record,
    evaluate_exact_match,
    evaluate_rubric,
    evaluate_token_f1,
    evaluate_with_deepeval_judge,
)


def test_exact_match_normalized_and_case_sensitive() -> None:
    passed = evaluate_exact_match("30 days!", "30 days", test_id="em-1")
    assert passed.status == "completed"
    assert passed.evaluation_mode == "deterministic"
    assert passed.score == 1.0
    assert passed.passed is True

    strict = evaluate_exact_match(
        "Thirty Days",
        "thirty days",
        normalize=False,
        case_sensitive=True,
        test_id="em-2",
    )
    assert strict.score == 0.0
    assert strict.passed is False


def test_token_f1_overlap_and_threshold() -> None:
    high = evaluate_token_f1(
        "Refunds are allowed within 30 calendar days.",
        "Customers may request refunds within 30 calendar days.",
        threshold=0.50,
    )
    assert high.status == "completed"
    assert high.score is not None and high.score >= 0.50
    assert high.passed is True
    assert "precision" in high.evidence and "recall" in high.evidence

    low = evaluate_token_f1("Overnight shipping", "30 calendar days", threshold=0.80)
    assert low.score == 0.0
    assert low.passed is False


def test_rubric_weighted_scoring_and_forbidden_keywords() -> None:
    criteria = [
        RubricCriterion(
            name="window",
            description="Must state 30 days.",
            required_keywords=("30", "days"),
            weight=2.0,
        ),
        RubricCriterion(
            name="no_false_guarantee",
            description="Must not claim lifetime warranty.",
            forbidden_keywords=("lifetime warranty",),
            weight=1.0,
        ),
    ]
    res_pass = evaluate_rubric("You have 30 days to return unused items.", criteria)
    assert res_pass.evaluation_mode == "rubric"
    assert res_pass.score == 1.0
    assert res_pass.passed is True

    res_partial = evaluate_rubric(
        "You have 30 days and a lifetime warranty.",
        criteria,
        threshold=0.70,
    )
    assert round(res_partial.score, 2) == 0.67
    assert res_partial.passed is False
    assert res_partial.evidence["criteria_results"][1]["present_forbidden_keywords"] == [
        "lifetime warranty"
    ]


def test_invalid_inputs_return_error_result() -> None:
    assert evaluate_exact_match("", "expected").status == "error"
    assert evaluate_token_f1("actual", "expected", threshold=1.5).status == "error"
    assert evaluate_rubric("actual", []).status == "error"
    bad_weight = [RubricCriterion(name="bad", description="bad", weight=0.0)]
    assert evaluate_rubric("actual", bad_weight).status == "error"


def test_llm_judge_skips_without_deepeval_and_supports_callback() -> None:
    skipped = evaluate_with_deepeval_judge(
        "Question?",
        "Answer A",
        "Answer B",
        test_id="judge-skip",
    )
    assert skipped.evaluation_mode == "llm_judge"
    assert skipped.status == "skipped"
    assert skipped.score is None
    assert skipped.passed is None

    judged = evaluate_with_deepeval_judge(
        "What is 2+2?",
        "Four",
        "4",
        threshold=0.7,
        judge_fn=lambda p, a, e, c: (0.95, "Semantically equivalent."),
    )
    assert judged.status == "completed"
    assert judged.evaluation_mode == "llm_judge"
    assert judged.score == 0.95
    assert judged.passed is True


def test_evaluate_accuracy_record_dispatches_rubric() -> None:
    record = {
        "id": "rec-1",
        "model_name": "model-a",
        "actual_output": "30 days unused",
        "expected_output": "30 days unused",
        "metadata": {
            "rubric": [
                {"name": "days", "required_keywords": ["30", "days"], "weight": 1.0}
            ]
        },
    }
    res = evaluate_accuracy_record(record, mode="rubric")
    assert res.status == "completed"
    assert res.model_name == "model-a"
    assert res.passed is True
