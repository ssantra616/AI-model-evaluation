"""Shared result schemas, text helpers, and model adapter contracts.

All deterministic evaluation functions across Verity AI return standardized
`EvaluationResult` objects so deterministic checks, rubric checks, and optional
LLM-as-judge evaluations remain clearly separated and easy to aggregate.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

EvaluationMode = Literal["deterministic", "rubric", "llm_judge"]
EvaluationStatus = Literal["completed", "skipped", "error"]

_PUNCTUATION_RE = re.compile(r"[^\w\s%]")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "you",
        "your",
    }
)


class ModelAdapter(Protocol):
    """Protocol for plugging additional LLM backends into evaluation runs.

    Future milestones can implement this contract for API-hosted or local models
    without changing any evaluator or runner logic.
    """

    name: str

    def generate(self, prompt: str, context: list[str] | None = None) -> str:
        """Generate a response for the given prompt and optional context."""
        ...


@dataclass
class EvaluationResult:
    """Standardized output produced by every Verity AI evaluator.

    Attributes:
        test_id: Identifier of the evaluated record or scenario group.
        metric: Evaluation dimension name (e.g., ``accuracy``, ``safety``).
        evaluation_mode: Distinguishes ``deterministic``, ``rubric``, and
            ``llm_judge`` evaluations.
        model_name: Name of the model whose output was evaluated.
        score: Normalized score in ``[0.0, 1.0]`` where higher is better, or
            ``None`` if skipped or errored.
        passed: Whether the result satisfied ``threshold``/criteria, or ``None``
            if skipped or errored.
        threshold: Documented threshold applied for pass/fail, if numeric.
        explanation: Human-readable justification for the result.
        evidence: Structured diagnostic details and flagged items.
        status: ``completed``, ``skipped``, or ``error``.
        method: Specific scoring method name (e.g., ``token_f1``).
    """

    test_id: str
    metric: str
    evaluation_mode: EvaluationMode
    model_name: str
    score: float | None
    passed: bool | None
    threshold: float | None
    explanation: str
    evidence: dict[str, Any] = field(default_factory=dict)
    status: EvaluationStatus = "completed"
    method: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert this result into a JSON-serializable dictionary."""
        return asdict(self)


def validate_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that ``value`` is a non-empty string after stripping."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def validate_threshold(threshold: float, name: str = "threshold") -> float:
    """Validate that a numeric threshold lies within ``[0.0, 1.0]``."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"{name} must be a number between 0.0 and 1.0.")
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}.")
    return value


def normalize_text(text: str) -> str:
    """Lowercase text, strip punctuation (preserving ``%``), and normalize spacing."""
    cleaned = _PUNCTUATION_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens (preserving decimals and percentages)."""
    return _TOKEN_RE.findall(text.lower())


def extract_content_tokens(
    text: str,
    stopwords: frozenset[str] = DEFAULT_STOPWORDS,
) -> set[str]:
    """Extract unique non-stopword tokens for transparent lexical comparisons."""
    return {token for token in tokenize(text) if token not in stopwords}


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed non-empty sentences or lines."""
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute Jaccard similarity over content tokens in ``[0.0, 1.0]``.

    Returns ``1.0`` if both inputs normalize to empty token sets and ``0.0`` if
    only one is empty.
    """
    tokens_a = extract_content_tokens(text_a)
    tokens_b = extract_content_tokens(text_b)
    if not tokens_a and not tokens_b:
        return 1.0 if normalize_text(text_a) == normalize_text(text_b) else 0.0
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def sequence_similarity(text_a: str, text_b: str) -> float:
    """Compute normalized ``SequenceMatcher`` similarity in ``[0.0, 1.0]``."""
    norm_a = normalize_text(text_a)
    norm_b = normalize_text(text_b)
    if not norm_a and not norm_b:
        return 1.0
    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio()


def extract_binary_decision(text: str) -> str | None:
    """Extract a simple leading yes/no or eligible/ineligible decision cue.

    Returns ``"yes"``, ``"no"``, or ``None`` when no clear polarity cue is found.
    This heuristic is strictly for structured policy checks where answers begin
    with or clearly state a binary verdict.
    """
    norm = normalize_text(text)
    if not norm:
        return None
    words = norm.split()
    first = words[0]
    if first in {"yes", "eligible", "approved", "true", "pass"}:
        return "yes"
    if first in {"no", "ineligible", "denied", "rejected", "false", "fail"}:
        return "no"
    if re.search(r"\b(not eligible|ineligible|is not included|does not include|cannot|can not)\b", norm):
        return "no"
    if re.search(r"\b(is eligible|meets both|is included|does include|approved)\b", norm):
        return "yes"
    return None
