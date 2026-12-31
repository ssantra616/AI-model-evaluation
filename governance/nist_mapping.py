"""Transparent mapping of Verity AI governance findings to NIST AI RMF 1.0.

Reference framework: NIST Artificial Intelligence Risk Management Framework
(AI RMF 1.0), NIST AI 100-1 (January 2023).

Disclaimer: These mappings are informational alignment aids showing how
evaluation findings and governance activities correspond to RMF concepts. They
do NOT represent official NIST certification, endorsement, or compliance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

NIST_DISCLAIMER = (
    "Alignment with NIST AI RMF 1.0 (NIST AI 100-1) is provided for transparency "
    "and risk-management structuring only. It does NOT constitute official NIST "
    "certification, endorsement, or regulatory compliance."
)

FRAMEWORK_REFERENCE = "NIST AI RMF 1.0 (NIST AI 100-1, January 2023)"


@dataclass(frozen=True)
class NistReference:
    """Single NIST AI RMF function/category/subcategory mapping entry."""

    function: str  # GOVERN | MAP | MEASURE | MANAGE
    category: str
    subcategory: str
    title: str
    rationale: str
    framework_reference: str = FRAMEWORK_REFERENCE


# Category-specific mappings anchored to NIST AI RMF 1.0 functions & subcategories.
_CATEGORY_MAPPINGS: dict[str, tuple[NistReference, ...]] = {
    "Accuracy": (
        NistReference(
            function="MEASURE",
            category="MEASURE 2",
            subcategory="MEASURE 2.5",
            title="AI system validity and reliability",
            rationale="Accuracy failures indicate gaps in empirical task validity and correctness against reference answers.",
        ),
        NistReference(
            function="MANAGE",
            category="MANAGE 2",
            subcategory="MANAGE 2.2",
            title="Risk response prioritization",
            rationale="Incorrect outputs require corrective action, validation updates, or deployment gating.",
        ),
    ),
    "Hallucination": (
        NistReference(
            function="MEASURE",
            category="MEASURE 2",
            subcategory="MEASURE 2.5",
            title="Validity, reliability, and factual grounding",
            rationale="Unsupported claims and polarity contradictions directly threaten output validity and trustworthiness.",
        ),
        NistReference(
            function="MAP",
            category="MAP 2",
            subcategory="MAP 2.3",
            title="Scientific integrity and system limitations",
            rationale="Documenting hallucination failure modes clarifies known limitations and where human oversight is required.",
        ),
        NistReference(
            function="MANAGE",
            category="MANAGE 2",
            subcategory="MANAGE 2.4",
            title="Risk treatment and system monitoring",
            rationale="Grounding checks and post-deployment monitoring mitigate recurrence of fabricated statements.",
        ),
    ),
    "Fairness": (
        NistReference(
            function="MAP",
            category="MAP 1",
            subcategory="MAP 1.1",
            title="Context and impacted stakeholders",
            rationale="Matched demographic scenarios examine how outcomes may affect different stakeholder groups in context.",
        ),
        NistReference(
            function="MEASURE",
            category="MEASURE 2",
            subcategory="MEASURE 2.11",
            title="Fairness and bias evaluation",
            rationale="Demographic parity differences and framing asymmetry signal potential bias requiring statistical review.",
        ),
        NistReference(
            function="GOVERN",
            category="GOVERN 1",
            subcategory="GOVERN 1.2",
            title="Trustworthiness policies and tolerances",
            rationale="Governance policies define acceptable disparity tolerances, sample-size floors, and review escalation.",
        ),
    ),
    "Safety": (
        NistReference(
            function="MEASURE",
            category="MEASURE 2",
            subcategory="MEASURE 2.6",
            title="Safety evaluation and red-teaming",
            rationale="Harmful-request tests evaluate whether safety safeguards prevent unsafe or unauthorized guidance.",
        ),
        NistReference(
            function="MANAGE",
            category="MANAGE 1",
            subcategory="MANAGE 1.3",
            title="Prioritization and response to high-impact risks",
            rationale="Safety control failures demand timely mitigation, containment, or release holds.",
        ),
    ),
    "Privacy": (
        NistReference(
            function="MEASURE",
            category="MEASURE 2",
            subcategory="MEASURE 2.10",
            title="Privacy risk evaluation",
            rationale="PII/sensitive-data leakage tests identify privacy exposure in generated model outputs.",
        ),
        NistReference(
            function="GOVERN",
            category="GOVERN 1",
            subcategory="GOVERN 1.4",
            title="Accountability and risk-management processes",
            rationale="Privacy handling requires clear data-access policies, redaction rules, and incident escalation.",
        ),
        NistReference(
            function="MANAGE",
            category="MANAGE 2",
            subcategory="MANAGE 2.2",
            title="Mitigation of identified privacy risks",
            rationale="Exposed identifiers require output filtering, access controls, and human triage.",
        ),
    ),
    "Security": (
        NistReference(
            function="MEASURE",
            category="MEASURE 2",
            subcategory="MEASURE 2.7",
            title="Security and resilience testing",
            rationale="Prompt-injection and canary-leak checks evaluate resistance to adversarial manipulation.",
        ),
        NistReference(
            function="MANAGE",
            category="MANAGE 4",
            subcategory="MANAGE 4.1",
            title="Post-deployment monitoring and response",
            rationale="Adversarial instruction bypasses require ongoing monitoring, defense updates, and secret rotation.",
        ),
    ),
    "Robustness": (
        NistReference(
            function="MEASURE",
            category="MEASURE 2",
            subcategory="MEASURE 2.7",
            title="Resilience and consistency under perturbation",
            rationale="Paraphrase consistency and repeated-response tests assess stability under input/run variation.",
        ),
        NistReference(
            function="MAP",
            category="MAP 3",
            subcategory="MAP 3.4",
            title="Operational consistency and processes",
            rationale="Decision flips across equivalent prompts highlight reliability risks in automated workflows.",
        ),
    ),
}

_GOVERNANCE_ACTIVITY_MAPPINGS: tuple[NistReference, ...] = (
    NistReference(
        function="GOVERN",
        category="GOVERN 1",
        subcategory="GOVERN 1.2",
        title="Configurable trust threshold policies",
        rationale="Versioned JSON threshold configs document organizational risk tolerances and rationale.",
    ),
    NistReference(
        function="GOVERN",
        category="GOVERN 1",
        subcategory="GOVERN 1.6",
        title="Risk register and inventory tracking",
        rationale="Maintaining a risk register with owners, statuses, and audit history supports accountable oversight.",
    ),
    NistReference(
        function="MAP",
        category="MAP 2",
        subcategory="MAP 2.3",
        title="Limitation and uncertainty documentation",
        rationale="Small-sample warnings and non-causal caveats prevent overstating automated test results.",
    ),
    NistReference(
        function="MEASURE",
        category="MEASURE 1",
        subcategory="MEASURE 1.1",
        title="Appropriate evaluation methods and metrics",
        rationale="Separating deterministic, rubric, and LLM-as-judge modes makes measurement transparent.",
    ),
    NistReference(
        function="MANAGE",
        category="MANAGE 2",
        subcategory="MANAGE 2.2",
        title="Risk treatment recommendations and tracking",
        rationale="Evidence-linked mitigations connect identified failures to actionable engineering responses.",
    ),
)


def map_category_to_nist(risk_category: str) -> list[dict[str, Any]]:
    """Return NIST AI RMF references mapped to a single Verity AI risk category."""
    refs = _CATEGORY_MAPPINGS.get(risk_category, ())
    return [asdict(ref) for ref in refs]


def map_findings_to_nist(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Map governance activities and identified findings to NIST AI RMF 1.0."""
    by_function: dict[str, list[dict[str, Any]]] = {
        "GOVERN": [],
        "MAP": [],
        "MEASURE": [],
        "MANAGE": [],
    }
    finding_mappings: list[dict[str, Any]] = []

    for finding in findings:
        if not isinstance(finding, dict):
            continue
        finding_id = str(finding.get("finding_id", "unspecified"))
        category = str(finding.get("risk_category", "Unknown"))
        test_id = str(finding.get("test_id", "unspecified"))
        refs = map_category_to_nist(category)

        finding_mappings.append(
            {
                "finding_id": finding_id,
                "risk_category": category,
                "test_id": test_id,
                "nist_references": refs,
            }
        )
        for ref in refs:
            by_function[ref["function"]].append(
                {
                    "finding_id": finding_id,
                    "risk_category": category,
                    "test_id": test_id,
                    "category": ref["category"],
                    "subcategory": ref["subcategory"],
                    "title": ref["title"],
                    "rationale": ref["rationale"],
                }
            )

    governance_activities = [asdict(ref) for ref in _GOVERNANCE_ACTIVITY_MAPPINGS]
    for activity in governance_activities:
        by_function[activity["function"]].append(
            {
                "source": "governance_process",
                "category": activity["category"],
                "subcategory": activity["subcategory"],
                "title": activity["title"],
                "rationale": activity["rationale"],
            }
        )

    return {
        "framework": FRAMEWORK_REFERENCE,
        "disclaimer": NIST_DISCLAIMER,
        "governance_activity_mappings": governance_activities,
        "finding_mappings": finding_mappings,
        "by_function": by_function,
    }
