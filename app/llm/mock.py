"""Deterministic offline mock LLM provider."""

from __future__ import annotations

import re

from app.llm.base import LLMProvider

_WORD_RE = re.compile(r"[a-z0-9']+")
_IGNORED_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "could",
        "doing",
        "earlier",
        "for",
        "from",
        "hope",
        "i",
        "if",
        "in",
        "is",
        "it",
        "kindly",
        "mentioned",
        "of",
        "on",
        "or",
        "please",
        "thank",
        "that",
        "the",
        "this",
        "to",
        "advance",
        "was",
        "well",
        "with",
        "wondering",
        "you",
    }
)


class MockProvider(LLMProvider):
    """Default offline deterministic provider for development and A/B demos."""

    def generate(self, prompt: str, tier: str) -> str:
        """Return a deterministic structured response anchored to core prompt keywords."""
        words = _WORD_RE.findall(prompt.lower())
        keywords: list[str] = []
        for word in words:
            if word not in _IGNORED_WORDS and word not in keywords:
                keywords.append(word)
            if len(keywords) >= 8:
                break

        if not keywords:
            return f"[Mock:{tier}] No actionable keywords detected in prompt."

        topic_summary = ", ".join(keywords)
        return (
            f"[Mock:{tier}] Response covering key requirements ({topic_summary}): "
            f"1) Address the core objective clearly. "
            f"2) Follow all stated numbers, negations, and format constraints. "
            f"3) Deliver a concise, accurate answer."
        )
