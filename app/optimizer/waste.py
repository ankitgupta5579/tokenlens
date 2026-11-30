"""Token waste analyzer summarizing removed fillers and duplicate sentences."""

from __future__ import annotations

from dataclasses import dataclass

from app.optimizer.compressor import CompressionResult
from app.optimizer.tokens import count_tokens


@dataclass(frozen=True)
class WasteSummary:
    """Summary of token waste detected during prompt compression."""

    filler_phrases: int
    duplicate_sentences: int
    tokens_wasted: int
    items: list[str]


def waste_report(
    original: str,
    compressed_info: CompressionResult,
    encoding_name: str = "cl100k_base",
) -> WasteSummary:
    """Build a waste breakdown from the original prompt and compression metadata."""
    tokens_before = count_tokens(original, encoding_name=encoding_name)
    tokens_after = count_tokens(compressed_info.compressed_text, encoding_name=encoding_name)
    tokens_wasted = max(0, tokens_before - tokens_after)

    return WasteSummary(
        filler_phrases=compressed_info.filler_phrases,
        duplicate_sentences=compressed_info.duplicate_sentences,
        tokens_wasted=tokens_wasted,
        items=list(compressed_info.removed_items),
    )
