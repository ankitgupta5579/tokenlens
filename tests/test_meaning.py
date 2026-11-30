"""Tests for heuristic meaning-preservation checks."""

from __future__ import annotations

from app.optimizer.compressor import compress
from app.optimizer.meaning import meaning_check


def test_dropping_not_gives_review_verdict() -> None:
    original = "Please do not delete the 3 production tables in JSON output."
    bad_optimized = "Delete the 3 production tables in JSON output."

    result = meaning_check(original, bad_optimized)

    assert result.negations_kept is False
    assert result.verdict == "review"


def test_normal_verbose_prompt_gives_safe_verdict() -> None:
    original = (
        "I hope you are doing well! I was wondering if you could please kindly explain "
        "Python decorators with at least 2 examples in JSON format. "
        "Do not use external libraries. Thank you in advance!"
    )
    compressed = compress(original).compressed_text
    result = meaning_check(original, compressed)

    assert result.numbers_kept is True
    assert result.negations_kept is True
    assert result.constraints_kept is True
    assert result.keyword_retention_pct >= 85.0
    assert result.verdict == "safe"


def test_dropping_number_or_constraint_gives_review_verdict() -> None:
    original = "Return exactly 5 items as bullets."
    bad_optimized = "Return items."

    result = meaning_check(original, bad_optimized)

    assert result.numbers_kept is False
    assert result.constraints_kept is False
    assert result.verdict == "review"
