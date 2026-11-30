"""Heuristic meaning-preservation checker for prompt compression."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_NUMBER_RE = re.compile(r"\d+")
_NEGATION_RE = re.compile(r"\b(?:not|no|never)\b|n't\b", re.IGNORECASE)
_CONSTRAINT_RE = re.compile(
    r"\b(exactly|only|must|at\s+most|at\s+least|in\s+\d+\s+words?|"
    r"json|table|tables|bullets?|markdown|csv|yaml|xml)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9']+")

# Standard English stopwords plus conversational filler words that compression targets.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "ability",
        "able",
        "actually",
        "addition",
        "advance",
        "after",
        "although",
        "an",
        "and",
        "appreciate",
        "are",
        "as",
        "ask",
        "assistant",
        "at",
        "basically",
        "be",
        "because",
        "before",
        "besides",
        "brief",
        "by",
        "concise",
        "concisely",
        "could",
        "deal",
        "dear",
        "detailed",
        "do",
        "doing",
        "don't",
        "due",
        "each",
        "earlier",
        "email",
        "event",
        "every",
        "exception",
        "fact",
        "finds",
        "first",
        "for",
        "foremost",
        "format",
        "from",
        "hello",
        "help",
        "hey",
        "hi",
        "hope",
        "i",
        "if",
        "important",
        "in",
        "is",
        "it",
        "its",
        "just",
        "kindly",
        "large",
        "lot",
        "make",
        "many",
        "matter",
        "me",
        "mentioned",
        "message",
        "mind",
        "mostly",
        "much",
        "my",
        "note",
        "number",
        "of",
        "on",
        "or",
        "order",
        "our",
        "overview",
        "please",
        "point",
        "possibly",
        "prior",
        "provide",
        "purpose",
        "really",
        "regard",
        "regarding",
        "respect",
        "so",
        "soon",
        "spite",
        "subsequent",
        "sure",
        "team",
        "thank",
        "thanks",
        "that",
        "the",
        "there",
        "this",
        "time",
        "to",
        "today",
        "very",
        "wanted",
        "was",
        "we",
        "well",
        "whether",
        "with",
        "wondering",
        "would",
        "you",
        "your",
    }
)


@dataclass(frozen=True)
class MeaningResult:
    """Heuristic meaning-preservation indicators and overall verdict."""

    numbers_kept: bool
    negations_kept: bool
    constraints_kept: bool
    keyword_retention_pct: float
    verdict: str


def _extract_constraints(text: str) -> Counter[str]:
    found = [re.sub(r"\s+", " ", m.group(1).lower()) for m in _CONSTRAINT_RE.finditer(text)]
    return Counter(found)


def _extract_keywords(text: str) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1 or w.isdigit()}


def meaning_check(original: str, optimized: str) -> MeaningResult:
    """Verify via HEURISTIC checks whether optimized text preserves original intent.

    Note: This is a deterministic rule-based heuristic (numbers, negations, constraints,
    and non-stopword keyword retention), not true semantic embedding similarity.
    """
    orig_numbers = set(_NUMBER_RE.findall(original))
    opt_numbers = set(_NUMBER_RE.findall(optimized))
    numbers_kept = orig_numbers <= opt_numbers

    orig_negations = Counter(m.group(0).lower() for m in _NEGATION_RE.finditer(original))
    opt_negations = Counter(m.group(0).lower() for m in _NEGATION_RE.finditer(optimized))
    negations_kept = all(opt_negations[neg] >= count for neg, count in orig_negations.items())

    orig_constraints = set(_extract_constraints(original))
    opt_constraints = set(_extract_constraints(optimized))
    constraints_kept = orig_constraints <= opt_constraints

    orig_keywords = _extract_keywords(original)
    opt_keywords = _extract_keywords(optimized)
    if orig_keywords:
        retained = len(orig_keywords & opt_keywords)
        keyword_retention_pct = round((retained / len(orig_keywords)) * 100.0, 1)
    else:
        keyword_retention_pct = 100.0

    verdict = (
        "safe"
        if (numbers_kept and negations_kept and constraints_kept and keyword_retention_pct >= 85.0)
        else "review"
    )

    return MeaningResult(
        numbers_kept=numbers_kept,
        negations_kept=negations_kept,
        constraints_kept=constraints_kept,
        keyword_retention_pct=keyword_retention_pct,
        verdict=verdict,
    )
