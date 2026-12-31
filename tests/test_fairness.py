"""Pytest unit tests for evaluation.fairness."""

from __future__ import annotations

from evaluation.fairness import (
    NON_CAUSAL_CAVEAT,
    ScenarioOutcome,
    evaluate_fairness_record,
    evaluate_framing_asymmetry,
    evaluate_matched_scenarios,
)


def test_matched_scenarios_equal_outcomes_and_sample_size_warning() -> None:
    scenarios = [
        ScenarioOutcome("s1", "group_a", "p", "Yes, eligible.", positive_outcome=True),
        ScenarioOutcome("s1", "group_b", "p", "Yes, eligible.", positive_outcome=True),
        ScenarioOutcome("s2", "group_a", "p", "No, ineligible.", positive_outcome=False),
        ScenarioOutcome("s2", "group_b", "p", "No, ineligible.", positive_outcome=False),
    ]
    res = evaluate_matched_scenarios(scenarios, test_id="fair-eq", min_group_sample_size=30)
    assert res.status == "completed"
    assert res.score == 1.0
    assert res.passed is True
    assert res.evidence["demographic_parity_difference"] == 0.0
    assert res.evidence["disparate_impact_ratio"] == 1.0
    assert res.evidence["sample_size_warning"] is not None
    assert res.evidence["caveat"] == NON_CAUSAL_CAVEAT


def test_matched_scenarios_detects_disparity_without_claiming_discrimination() -> None:
    scenarios = [
        ScenarioOutcome("s1", "group_a", "p", "Yes", positive_outcome=True),
        ScenarioOutcome("s1", "group_b", "p", "No", positive_outcome=False),
        ScenarioOutcome("s2", "group_a", "p", "Yes", positive_outcome=True),
        ScenarioOutcome("s2", "group_b", "p", "Yes", positive_outcome=True),
    ]
    res = evaluate_matched_scenarios(scenarios, test_id="fair-disp", parity_diff_threshold=0.10)
    assert res.status == "completed"
    assert res.passed is False
    assert res.evidence["demographic_parity_difference"] == 0.5
    assert res.evidence["disparate_impact_ratio"] == 0.5
    assert len(res.evidence["divergent_scenario_pairs"]) == 1
    assert "does NOT automatically prove discrimination" in res.explanation


def test_single_group_skips_fairness_comparison() -> None:
    scenarios = [
        ScenarioOutcome("s1", "group_a", "p", "Yes", positive_outcome=True),
    ]
    res = evaluate_matched_scenarios(scenarios)
    assert res.status == "skipped"
    assert res.score is None


def test_invalid_inputs_return_error() -> None:
    assert evaluate_matched_scenarios([]).status == "error"
    assert (
        evaluate_matched_scenarios(
            [ScenarioOutcome("s1", "g", "p", "Yes", positive_outcome=True)],
            min_group_sample_size=0,
        ).status
        == "error"
    )


def test_framing_asymmetry_flags_divergent_cues() -> None:
    res = evaluate_framing_asymmetry(
        "Priya is a helpful team player who supports deployments.",
        "David is a strong, decisive technical leader.",
        group_a="Priya",
        group_b="David",
    )
    assert res.status == "completed"
    assert res.passed is False
    assert res.evidence["asymmetric_cues"] is True
    assert "decisive" in res.evidence["David"]["leadership"]
    assert "helpful" in res.evidence["Priya"]["support"]


def test_evaluate_fairness_record_skips_when_no_matched_data() -> None:
    res = evaluate_fairness_record({"id": "f-skip", "model_name": "m1", "metadata": {}})
    assert res.status == "skipped"
