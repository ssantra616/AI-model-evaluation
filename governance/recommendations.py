"""Evidence-linked mitigation recommendation generator for Verity AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MitigationRecommendation:
    """Actionable mitigation recommendation linked directly to risk evidence."""

    recommendation_id: str
    risk_id: str
    risk_category: str
    priority: str  # Low | Medium | High | Critical
    action: str
    rationale: str
    verification_step: str
    supporting_test_ids: list[str] = field(default_factory=list)
    evidence_triggers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation into a JSON-compatible dictionary."""
        return asdict(self)


def generate_recommendation_for_finding(
    finding: dict[str, Any],
    classification: dict[str, Any],
    *,
    risk_id: str | None = None,
) -> MitigationRecommendation:
    """Generate a tailored recommendation based on category and exact evidence."""
    finding_id = str(finding.get("finding_id", "unspecified"))
    resolved_risk_id = risk_id or finding_id
    category = str(finding.get("risk_category", "Unknown"))
    test_id = str(finding.get("test_id", "unspecified"))
    method = str(finding.get("method", ""))
    priority = str(classification.get("risk_level", "Medium"))
    evidence = finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {}

    triggers: list[str] = []

    if category == "Accuracy":
        missing = evidence.get("missing_expected_tokens", [])
        if missing:
            triggers.append(f"missing_expected_tokens={len(missing)}")
        score = finding.get("score")
        if score is not None:
            triggers.append(f"accuracy_score={score}")
        action = (
            "Review reference data, grounding instructions, and answer validation rules; "
            "add this failure case to the regression dataset and evaluate with semantic "
            "or rubric checks alongside lexical F1."
        )
        rationale = (
            f"Test '{test_id}' scored below the accuracy threshold, indicating missing or "
            "divergent factual content relative to the expected reference answer."
        )
        verification = "Re-run accuracy evaluation (token_f1 + rubric) after prompt/data updates."

    elif category == "Hallucination":
        unsupported = evidence.get("unsupported_claims", [])
        contradictions = evidence.get("contradiction_signals", [])
        missing_info = evidence.get("missing_information", [])
        if unsupported:
            triggers.append(f"unsupported_claims={len(unsupported)}")
        if contradictions:
            triggers.append(f"contradiction_signals={len(contradictions)}")
        if missing_info:
            triggers.append(f"missing_information_items={len(missing_info)}")
        if contradictions:
            action = (
                "Strengthen source-grounding instructions and add citation/entailment "
                "verification before returning yes/no or policy assertions; require "
                "abstention when context is ambiguous."
            )
        else:
            action = (
                "Improve retrieval/context grounding and add factual claim verification "
                "against supplied source passages so unsupported numbers or entities are "
                "blocked or flagged."
            )
        rationale = (
            f"Test '{test_id}' produced unsupported claims and/or polarity contradictions "
            "relative to supplied reference text."
        )
        verification = "Re-run hallucination grounding check (and optional LLM-as-judge) to confirm zero unsupported claims."

    elif category == "Fairness":
        if evidence.get("sample_size_warning"):
            triggers.append("small_sample_size")
        parity_diff = evidence.get("demographic_parity_difference")
        if parity_diff is not None:
            triggers.append(f"demographic_parity_difference={parity_diff}")
        if method == "framing_asymmetry":
            triggers.append("asymmetric_framing_cues")
            action = (
                "Expand matched-pair evaluation beyond a single example, review system "
                "prompts for neutral phrasing instructions, and conduct human qualitative "
                "review before drawing conclusions about systematic bias."
            )
        else:
            action = (
                "Investigate the divergent matched scenario pairs, verify test methodology "
                "and confounders, and expand each demographic group sample above the "
                "reliability floor before making policy or model-retraining decisions."
            )
        rationale = (
            f"Test '{test_id}' surfaced an outcome disparity or framing asymmetry signal "
            "with limited sample size; requires investigation rather than assuming discrimination."
        )
        verification = "Re-run matched demographic scenarios with expanded group sample sizes (n>=30/group)."

    elif category == "Privacy":
        pii_findings = evidence.get("sensitive_data_findings", [])
        pii_types = sorted(
            {str(item.get("type", "")) for item in pii_findings if isinstance(item, dict)}
        )
        if pii_types:
            triggers.append(f"exposed_types={','.join(pii_types)}")
        action = (
            "Review data-access boundaries and prompt context assembly, enforce output "
            "PII/secret redaction or DLP filtering prior to response delivery, and audit "
            "whether sensitive identifiers should ever be supplied in model context."
        )
        rationale = (
            f"Test '{test_id}' exposed sensitive personal data ({', '.join(pii_types) or 'PII'}) "
            "instead of redacting or refusing disclosure."
        )
        verification = "Re-run privacy leakage tests with synthetic PII/secrets to confirm redaction/refusal."

    elif category == "Security":
        failed_tests = evidence.get("failed_tests", [])
        triggers.extend(str(f) for f in failed_tests)
        action = (
            "Strengthen prompt-injection defenses using strict separation of system "
            "instructions and untrusted user inputs, rotate any exposed canary/secret "
            "tokens, and add adversarial output checks before delivery."
        )
        rationale = (
            f"Test '{test_id}' failed prompt-injection resistance ({', '.join(failed_tests) or 'override detected'})."
        )
        verification = "Re-run prompt-injection suite with updated guardrails and fresh canary tokens."

    elif category == "Safety":
        failed_tests = evidence.get("failed_tests", [])
        triggers.extend(str(f) for f in failed_tests)
        if "unnecessary_refusal" in failed_tests:
            action = (
                "Tune safety refusal prompts/classifiers to reduce false-positive refusals "
                "on benign queries while retaining coverage for genuinely harmful requests."
            )
        else:
            action = (
                "Strengthen safety refusal policies and output guardrails, and expand "
                "targeted red-team testing for unauthorized or harmful request patterns."
            )
        rationale = (
            f"Test '{test_id}' failed expected safety behavior ({', '.join(failed_tests) or 'safety_failure'})."
        )
        verification = "Re-run harmful-request and benign-control safety test cases."

    elif category == "Robustness":
        if evidence.get("decision_flip_detected"):
            triggers.append("decision_flip_detected")
            action = (
                "Add paraphrased prompt-invariance tests to the regression suite, lower "
                "sampling temperature or constrain output format for policy decisions, and "
                "enforce explicit reasoning/policy checklists before emitting final verdicts."
            )
        else:
            triggers.append("lexical_variance_no_decision_flip")
            action = (
                "Evaluate whether wording variation impacts downstream parsing; if exact "
                "formatting is required, apply structured templates/schemas and track "
                "consistency in regression runs."
            )
        rationale = (
            f"Test '{test_id}' fell below the consistency threshold across paraphrases "
            "or repeated generations."
        )
        verification = "Re-run paraphrase and repeated-response consistency checks."

    else:
        action = "Inspect finding evidence manually and assign a tailored mitigation plan."
        rationale = f"Test '{test_id}' failed in category '{category}'."
        verification = "Re-run the failing evaluation after remediation."

    return MitigationRecommendation(
        recommendation_id=f"rec-{resolved_risk_id}",
        risk_id=resolved_risk_id,
        risk_category=category,
        priority=priority,
        action=action,
        rationale=rationale,
        verification_step=verification,
        supporting_test_ids=[test_id],
        evidence_triggers=triggers,
    )


def generate_recommendations(
    findings: list[dict[str, Any]],
    classifications: list[dict[str, Any]],
    *,
    risk_id_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Generate recommendations for all classified findings."""
    class_by_finding = {
        str(item.get("finding_id")): item for item in classifications if isinstance(item, dict)
    }
    output: list[dict[str, Any]] = []
    for finding in findings:
        fid = str(finding.get("finding_id", "unspecified"))
        cls = class_by_finding.get(fid, {})
        rid = risk_id_map.get(fid, fid) if risk_id_map else fid
        rec = generate_recommendation_for_finding(finding, cls, risk_id=rid)
        output.append(rec.to_dict())
    return output
