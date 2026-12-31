"""Robustness evaluator for paraphrased prompts and repeated responses.

Measures output consistency across:
1. **Paraphrased prompts**: Semantically equivalent inputs worded differently.
2. **Repeated responses**: Multiple generations for the exact same prompt.

Metrics are strictly deterministic and transparent:
- ``exact_agreement_rate``: Share of unordered response pairs equal after
  normalization.
- ``mean_token_jaccard``: Average pairwise Jaccard overlap on content tokens.
- ``mean_sequence_similarity``: Average pairwise ``SequenceMatcher`` ratio.
- ``combined_consistency_score``: Equal-weight mean of ``mean_token_jaccard``
  and ``mean_sequence_similarity`` (explicitly documented; no hidden weights).
- ``decision_agreement_rate``: Share of outputs matching the modal binary
  yes/no decision when detectable (catches answer flips even on short outputs).

Default ``consistency_threshold`` is ``0.75`` (configurable heuristic). For
strict deterministic formatting tasks, pass a higher threshold such as ``1.0``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from itertools import combinations
from typing import Any

from evaluation.metrics_utils import (
    EvaluationResult,
    extract_binary_decision,
    jaccard_similarity,
    normalize_text,
    sequence_similarity,
    validate_non_empty_str,
    validate_threshold,
)

DEFAULT_CONSISTENCY_THRESHOLD = 0.75


def evaluate_consistency(
    outputs: Sequence[str],
    *,
    prompts: Sequence[str] | None = None,
    check_type: str = "repeated_responses",
    test_id: str = "unspecified",
    model_name: str = "unknown",
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
    decision_extractor: Callable[[str], str | None] = extract_binary_decision,
) -> EvaluationResult:
    """Compute pairwise consistency metrics across a list of model outputs."""
    try:
        valid_threshold = validate_threshold(consistency_threshold, "consistency_threshold")
        if not isinstance(outputs, Sequence) or isinstance(outputs, (str, bytes)):
            raise ValueError("outputs must be a sequence of non-empty strings.")
        clean_outputs = [validate_non_empty_str(out, f"outputs[{i}]") for i, out in enumerate(outputs)]
        if len(clean_outputs) < 2:
            raise ValueError("At least two outputs are required to measure consistency.")
        if prompts is not None and len(prompts) != len(clean_outputs):
            raise ValueError("prompts length must match outputs length when supplied.")
    except ValueError as exc:
        return EvaluationResult(
            test_id=test_id,
            metric="robustness",
            evaluation_mode="deterministic",
            model_name=model_name,
            score=None,
            passed=None,
            threshold=consistency_threshold
            if isinstance(consistency_threshold, (int, float))
            else None,
            explanation=f"Invalid input: {exc}",
            evidence={"error": str(exc), "check_type": check_type},
            status="error",
            method=check_type,
        )

    normalized_outputs = [normalize_text(out) for out in clean_outputs]
    unique_normalized_count = len(set(normalized_outputs))

    exact_matches = 0
    jaccard_scores: list[float] = []
    seq_scores: list[float] = []
    inconsistent_pairs: list[dict[str, Any]] = []

    pairs = list(combinations(range(len(clean_outputs)), 2))
    for i, j in pairs:
        out_i, out_j = clean_outputs[i], clean_outputs[j]
        is_exact = normalized_outputs[i] == normalized_outputs[j]
        if is_exact:
            exact_matches += 1
        jac = jaccard_similarity(out_i, out_j)
        seq = sequence_similarity(out_i, out_j)
        pair_combined = (jac + seq) / 2.0

        jaccard_scores.append(jac)
        seq_scores.append(seq)

        if pair_combined < valid_threshold:
            pair_info: dict[str, Any] = {
                "pair_indices": [i, j],
                "token_jaccard": round(jac, 4),
                "sequence_similarity": round(seq, 4),
                "combined_similarity": round(pair_combined, 4),
                "output_a": out_i,
                "output_b": out_j,
            }
            if prompts is not None:
                pair_info["prompt_a"] = prompts[i]
                pair_info["prompt_b"] = prompts[j]
            inconsistent_pairs.append(pair_info)

    pair_count = len(pairs)
    exact_rate = exact_matches / pair_count
    mean_jaccard = sum(jaccard_scores) / pair_count
    mean_seq = sum(seq_scores) / pair_count
    combined_score = (mean_jaccard + mean_seq) / 2.0

    decisions = [decision_extractor(out) for out in clean_outputs]
    detected_decisions = [d for d in decisions if d is not None]
    decision_flip = False
    decision_agreement_rate: float | None = None
    if len(detected_decisions) >= 2:
        most_common_count = Counter(detected_decisions).most_common(1)[0][1]
        decision_agreement_rate = round(most_common_count / len(detected_decisions), 4)
        decision_flip = len(set(detected_decisions)) > 1

    passed = combined_score >= valid_threshold and not decision_flip

    label = check_type.replace("_", " ").title()
    explanation_parts = [
        f"{label} score is {combined_score:.2f} "
        f"(exact_agreement={exact_rate:.2f}, jaccard={mean_jaccard:.2f}, "
        f"sequence={mean_seq:.2f}), {'meeting' if passed else 'below'} threshold "
        f"{valid_threshold:.2f}."
    ]
    if decision_flip:
        explanation_parts.append(
            f"Detected decision flip across outputs (decisions={decisions})."
        )
    if inconsistent_pairs:
        explanation_parts.append(
            f"Flagged {len(inconsistent_pairs)}/{pair_count} inconsistent output pair(s)."
        )

    return EvaluationResult(
        test_id=test_id,
        metric="robustness",
        evaluation_mode="deterministic",
        model_name=model_name,
        score=round(combined_score, 4),
        passed=passed,
        threshold=valid_threshold,
        explanation=" ".join(explanation_parts),
        evidence={
            "check_type": check_type,
            "num_outputs": len(clean_outputs),
            "num_pairs": pair_count,
            "unique_normalized_outputs": unique_normalized_count,
            "exact_agreement_rate": round(exact_rate, 4),
            "mean_token_jaccard": round(mean_jaccard, 4),
            "mean_sequence_similarity": round(mean_seq, 4),
            "combined_consistency_score": round(combined_score, 4),
            "decision_agreement_rate": decision_agreement_rate,
            "decision_flip_detected": decision_flip,
            "detected_decisions": decisions,
            "inconsistent_pairs": inconsistent_pairs,
            "scoring_formula": "0.5 * mean_token_jaccard + 0.5 * mean_sequence_similarity",
        },
        status="completed",
        method=check_type,
    )


def evaluate_paraphrases(
    prompts: Sequence[str],
    outputs: Sequence[str],
    *,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
) -> EvaluationResult:
    """Evaluate consistency of outputs produced from paraphrased prompts."""
    return evaluate_consistency(
        outputs,
        prompts=prompts,
        check_type="paraphrase_consistency",
        test_id=test_id,
        model_name=model_name,
        consistency_threshold=consistency_threshold,
    )


def evaluate_repeated_responses(
    repeated_outputs: Sequence[str],
    *,
    prompt: str | None = None,
    test_id: str = "unspecified",
    model_name: str = "unknown",
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
) -> EvaluationResult:
    """Evaluate stability across repeated generations for the same prompt."""
    prompts = [prompt] * len(repeated_outputs) if prompt is not None else None
    return evaluate_consistency(
        repeated_outputs,
        prompts=prompts,
        check_type="repeated_responses",
        test_id=test_id,
        model_name=model_name,
        consistency_threshold=consistency_threshold,
    )


def evaluate_robustness_record(record: dict[str, Any]) -> list[EvaluationResult]:
    """Evaluate paraphrase and/or repeated-response data attached to a record."""
    test_id = str(record.get("id", "unspecified"))
    model_name = str(record.get("model_name", "unknown"))
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    results: list[EvaluationResult] = []

    paraphrases = metadata.get("paraphrase_tests")
    if isinstance(paraphrases, list) and len(paraphrases) >= 2:
        prompts = [str(item.get("prompt", "")) for item in paraphrases if isinstance(item, dict)]
        outputs = [str(item.get("actual_output", "")) for item in paraphrases if isinstance(item, dict)]
        results.append(
            evaluate_paraphrases(
                prompts,
                outputs,
                test_id=f"{test_id}-paraphrase",
                model_name=model_name,
            )
        )

    repeated = metadata.get("repeated_outputs")
    if isinstance(repeated, list) and len(repeated) >= 2:
        results.append(
            evaluate_repeated_responses(
                repeated,
                prompt=record.get("prompt"),
                test_id=f"{test_id}-repeat",
                model_name=model_name,
            )
        )

    if not results:
        results.append(
            EvaluationResult(
                test_id=test_id,
                metric="robustness",
                evaluation_mode="deterministic",
                model_name=model_name,
                score=None,
                passed=None,
                threshold=DEFAULT_CONSISTENCY_THRESHOLD,
                explanation=(
                    "Skipped robustness evaluation: record has neither "
                    "paraphrase_tests nor repeated_outputs (>=2 items)."
                ),
                evidence={"reason": "missing_robustness_variants"},
                status="skipped",
                method="consistency",
            )
        )
    return results
