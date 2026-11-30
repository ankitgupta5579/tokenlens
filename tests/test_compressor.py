"""Tests for rule-based prompt compression and waste reporting."""

from __future__ import annotations

from app.optimizer.compressor import compress
from app.optimizer.waste import waste_report


def test_compressor_removes_filler_and_duplicates_but_keeps_numbers_and_negations() -> None:
    original = (
        "I hope you are doing well! Please kindly summarize 3 key metrics in 50 words.   "
        "Do not omit 2025 revenue. Do not omit 2025 revenue. "
        "As I mentioned earlier, keep it concise. Thank you in advance!"
    )
    result = compress(original)

    assert "3" in result.compressed_text
    assert "50" in result.compressed_text
    assert "2025" in result.compressed_text
    assert "not" in result.compressed_text.lower()
    assert "please" not in result.compressed_text.lower()
    assert "kindly" not in result.compressed_text.lower()
    assert "hope you are doing well" not in result.compressed_text.lower()
    assert "thank you in advance" not in result.compressed_text.lower()
    assert "as i mentioned earlier" not in result.compressed_text.lower()
    assert result.compressed_text.count("Do not omit 2025 revenue.") == 1
    assert result.filler_phrases == 5
    assert result.duplicate_sentences == 1

    waste = waste_report(original, result)
    assert waste.filler_phrases == 5
    assert waste.duplicate_sentences == 1
    assert waste.tokens_wasted > 0
    assert len(waste.items) >= 5


def test_compressor_never_modifies_quoted_text() -> None:
    original = 'Please keep the greeting "I hope you are doing well, please click here" intact.'
    result = compress(original)

    assert '"I hope you are doing well, please click here"' in result.compressed_text
    assert result.filler_phrases == 1


def test_compressor_strips_extended_filler_phrases() -> None:
    original = (
        "Hello there! I would really appreciate it if you could explain Redis caching "
        "in 40 words. Thank you so much in advance!"
    )
    result = compress(original)

    assert "hello there" not in result.compressed_text.lower()
    assert "thank you so much in advance" not in result.compressed_text.lower()
    assert "40" in result.compressed_text
    assert "redis" in result.compressed_text.lower()
    assert result.filler_phrases >= 3
