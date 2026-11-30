"""Adaptive conversation context manager that retains relevant turns within budget."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.optimizer.compressor import _dedupe_clauses, compress
from app.optimizer.tokens import count_tokens

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class ContextMessageItem:
    """Normalized chat message representation."""

    role: str
    content: str


@dataclass(frozen=True)
class ContextTrimResult:
    """Result of adaptive context trimming."""

    trimmed_messages: list[ContextMessageItem]
    tokens_before: int
    tokens_after: int
    saving_pct: float
    dropped_count: int


def _message_tokens(messages: list[ContextMessageItem], encoding_name: str) -> int:
    # Include a small per-message framing overhead (~4 tokens) matching chat API accounting.
    return sum(count_tokens(msg.content, encoding_name=encoding_name) + 4 for msg in messages)


def _keyword_set(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2}


def trim_context(
    messages: list[ContextMessageItem],
    max_tokens: int,
    encoding_name: str = "cl100k_base",
) -> ContextTrimResult:
    """Compress messages and drop low-relevance outdated turns to fit within max_tokens."""
    if not messages:
        return ContextTrimResult(
            trimmed_messages=[],
            tokens_before=0,
            tokens_after=0,
            saving_pct=0.0,
            dropped_count=0,
        )

    tokens_before = _message_tokens(messages, encoding_name)

    compressed_msgs = []
    for idx, msg in enumerate(messages):
        text_out = compress(msg.content).compressed_text or msg.content.strip()
        if max_tokens > 0 and msg.role != "system" and idx < len(messages) - 1:
            deduped_text, _ = _dedupe_clauses(text_out)
            if deduped_text:
                text_out = deduped_text
        compressed_msgs.append(ContextMessageItem(role=msg.role, content=text_out))

    if max_tokens <= 0:
        tokens_after = _message_tokens(compressed_msgs, encoding_name)
        saving_pct = (
            round(((tokens_before - tokens_after) / tokens_before) * 100.0, 1)
            if tokens_before > 0
            else 0.0
        )
        return ContextTrimResult(
            trimmed_messages=compressed_msgs,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            saving_pct=saving_pct,
            dropped_count=0,
        )

    # Identify anchored indices: all system messages and the latest message.
    last_idx = len(compressed_msgs) - 1
    anchored: set[int] = {
        idx for idx, msg in enumerate(compressed_msgs) if msg.role == "system"
    }
    anchored.add(last_idx)

    # Query keywords from the latest user message (or last message overall).
    latest_user = next(
        (msg.content for msg in reversed(compressed_msgs) if msg.role == "user"),
        compressed_msgs[last_idx].content,
    )
    query_words = _keyword_set(latest_user)

    # Score non-anchored messages by relevance overlap + recency.
    candidates: list[tuple[float, int]] = []
    total_count = len(compressed_msgs)
    for idx, msg in enumerate(compressed_msgs):
        if idx in anchored:
            continue
        msg_words = _keyword_set(msg.content)
        overlap = len(msg_words & query_words) / max(1, len(query_words))
        recency = (idx + 1) / total_count
        score = overlap * 2.0 + recency
        candidates.append((score, idx))

    # Sort highest score first to retain the most relevant & recent context.
    candidates.sort(key=lambda item: (-item[0], -item[1]))

    kept_indices = set(anchored)
    current_tokens = _message_tokens(
        [compressed_msgs[i] for i in sorted(kept_indices)],
        encoding_name,
    )

    for _, idx in candidates:
        msg_cost = count_tokens(compressed_msgs[idx].content, encoding_name=encoding_name) + 4
        if current_tokens + msg_cost <= max_tokens:
            kept_indices.add(idx)
            current_tokens += msg_cost

    trimmed = [compressed_msgs[i] for i in sorted(kept_indices)]
    tokens_after = _message_tokens(trimmed, encoding_name)
    dropped_count = len(messages) - len(trimmed)
    saving_pct = (
        round(((tokens_before - tokens_after) / tokens_before) * 100.0, 1)
        if tokens_before > 0
        else 0.0
    )

    return ContextTrimResult(
        trimmed_messages=trimmed,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        saving_pct=saving_pct,
        dropped_count=dropped_count,
    )
