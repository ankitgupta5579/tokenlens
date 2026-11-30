"""Rule-based prompt compressor preserving numbers, negations, and quoted text."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from app.optimizer.tokens import count_tokens

_QUOTED_TEXT_RE = re.compile(
    r'"[^"\n]*"|(?<![A-Za-z0-9])\'[^\'\n]+\'(?![A-Za-z0-9])'
)

# Multi-word fillers ordered longest-first; matches never include numbers or negations.
_FILLER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(i\s+would\s+really\s+appreciate\s+it\s+if\s+you\s+could)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(i\s+would\s+appreciate\s+it\s+if\s+you\s+could)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(i\s+was\s+wondering\s+if\s+you\s+could)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(i\s+just\s+wanted\s+to\s+ask\s+if\s+you\s+could(?:\s+possibly)?)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(just\s+wanted\s+to\s+ask\s+if\s+you\s+could(?:\s+possibly)?)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(i\s+hope\s+this\s+(?:message|email)\s+finds\s+you\s+well)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(i\s+hope\s+you\s+are\s+doing\s+well(?:\s+today)?)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(i\s+really\s+appreciate\s+your\s+help)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(thank\s+you\s+so\s+much\s+for\s+your\s+help)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(thank\s+you\s+so\s+much\s+in\s+advance)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(thank\s+you\s+in\s+advance)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(thanks\s+in\s+advance)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(thanks\s+for\s+your\s+help)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(thanks\s+(?:so\s+much|a\s+lot)|many\s+thanks)\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b(as\s+i\s+mentioned\s+earlier)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b((?:hello|hi|dear)\s+(?:there|team|everyone|assistant|ai\s+assistant))\b[\s,!.]*", re.IGNORECASE),
    re.compile(r"\b((?:could|can|would)\s+you\s+(?:please|kindly))\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(i\s+(?:would\s+like|need|want)\s+you\s+to)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(if\s+you\s+don't\s+mind|would\s+you\s+mind)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(as\s+a\s+reminder|for\s+your\s+information)\b[\s,:]*", re.IGNORECASE),
    re.compile(r"\b(it\s+is\s+important\s+to\s+note\s+that)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(please\s+make\s+sure\s+(?:you|to))\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(make\s+sure\s+you)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(kindly)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(please)\b[\s,]*", re.IGNORECASE),
    re.compile(r"\b(basically|actually)\b[\s,]*", re.IGNORECASE),
    re.compile(r"(?:\s|^)\b(thank\s+you)\b[\s,!.]*$", re.IGNORECASE),
)

# Lossless connector/phrase compactions applied by default (preserve all numbers, negations, constraints).
_LOSSLESS_CONNECTOR_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bdue\s+to\s+the\s+fact\s+that\b", re.IGNORECASE), "because"),
    (re.compile(r"\bat\s+this\s+point\s+in\s+time\b", re.IGNORECASE), "now"),
    (re.compile(r"\bfor\s+the\s+purpose\s+of\b", re.IGNORECASE), "for"),
    (re.compile(r"\bin\s+the\s+event\s+that\b", re.IGNORECASE), "if"),
    (re.compile(r"\bwith\s+regard\s+to\b", re.IGNORECASE), "regarding"),
    (re.compile(r"\bwith\s+respect\s+to\b", re.IGNORECASE), "on"),
    (re.compile(r"\bin\s+addition\s+to\b", re.IGNORECASE), "besides"),
    (re.compile(r"\bwhether\s+or\s+not\b", re.IGNORECASE), "whether"),
    (re.compile(r"\beach\s+and\s+every\b", re.IGNORECASE), "every"),
    (re.compile(r"\bfirst\s+and\s+foremost\b", re.IGNORECASE), "first"),
    (re.compile(r"\ba\s+large\s+number\s+of\b", re.IGNORECASE), "many"),
    (re.compile(r"\bprior\s+to\b", re.IGNORECASE), "before"),
    (re.compile(r"\bsubsequent\s+to\b", re.IGNORECASE), "after"),
    (re.compile(r"\bin\s+the\s+near\s+future\b", re.IGNORECASE), "soon"),
    (re.compile(r"\bfor\s+the\s+most\s+part\b", re.IGNORECASE), "mostly"),
    (re.compile(r"\bin\s+spite\s+of\s+the\s+fact\s+that\b", re.IGNORECASE), "although"),
    (re.compile(r"\bwith\s+the\s+exception\s+of\b", re.IGNORECASE), "except"),
    (re.compile(r"\bas\s+a\s+matter\s+of\s+fact\b[\s,]*", re.IGNORECASE), ""),
    (re.compile(r"\b(?:has|have)\s+the\s+ability\s+to\b", re.IGNORECASE), "can"),
    (re.compile(r"\b(?:is|are)\s+able\s+to\b", re.IGNORECASE), "can"),
    (re.compile(r"\ba\s+great\s+deal\s+of\b", re.IGNORECASE), "much"),
    (re.compile(r"\ba\s+lot\s+of\b", re.IGNORECASE), "many"),
    (re.compile(r"\bgive\s+(?:me\s+)?a\s+(?:brief\s+)?overview\s+of\b", re.IGNORECASE), "summarize"),
    (re.compile(r"\bprovide\s+(?:me\s+)?(?:a\s+)?(?:detailed\s+)?summary\s+of\b", re.IGNORECASE), "summarize"),
    (re.compile(r"\bprovide\s+(?:me\s+)?(?:a\s+)?(?:detailed\s+)?list\s+of\b", re.IGNORECASE), "list"),
    (re.compile(r"\bin\s+a\s+concise(?:\s+and\s+clear)?\s+manner\b", re.IGNORECASE), "concisely"),
    (re.compile(r"\bin\s+JSON\s+format\b", re.IGNORECASE), "JSON"),
    (re.compile(r"\bin\s+(?:a\s+)?markdown\s+table\b", re.IGNORECASE), "markdown table"),
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class CompressionResult:
    """Result of rule-based prompt compression."""

    compressed_text: str
    removed_items: list[str]
    filler_phrases: int
    duplicate_sentences: int


def _protect_quotes(text: str) -> tuple[str, dict[str, str]]:
    """Temporarily replace quoted spans with opaque sentinels so rules never alter them."""
    quote_to_sentinel: dict[str, str] = {}
    sentinel_to_quote: dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        quoted = match.group(0)
        sentinel = quote_to_sentinel.get(quoted)
        if sentinel is None:
            sentinel = f"\x00QT{len(quote_to_sentinel)}\x00"
            quote_to_sentinel[quoted] = sentinel
            sentinel_to_quote[sentinel] = quoted
        return sentinel

    return _QUOTED_TEXT_RE.sub(_replace, text), sentinel_to_quote


def _restore_quotes(text: str, sentinels: dict[str, str]) -> str:
    for sentinel, quoted in sentinels.items():
        text = text.replace(sentinel, quoted)
    return text


def compress(text: str) -> CompressionResult:
    """Remove filler phrases, collapse whitespace, and drop duplicate sentences.

    Numbers, negations, and quoted spans are preserved intact.
    """
    if not text or not text.strip():
        return CompressionResult(
            compressed_text="",
            removed_items=[],
            filler_phrases=0,
            duplicate_sentences=0,
        )

    protected, sentinels = _protect_quotes(text)
    removed_items: list[str] = []
    filler_count = 0

    for pattern in _FILLER_PATTERNS:

        def _collect_and_strip(match: re.Match[str]) -> str:
            nonlocal filler_count
            phrase = re.sub(r"\s+", " ", match.group(1)).strip()
            removed_items.append(phrase)
            filler_count += 1
            return " "

        protected = pattern.sub(_collect_and_strip, protected)

    # Strip decorative ASCII divider lines (===, ---, ___, ***, ~~~) that waste tokens.
    protected = re.sub(r"(?:^|\n)[=\-*_~]{3,}[ \t]*(?=\n|$)", "\n", protected)

    # Apply lossless connector shorthands on quoted-protected text for extra token savings.
    for pattern, replacement in _LOSSLESS_CONNECTOR_RULES:
        protected = pattern.sub(replacement, protected)

    # Clean up spacing and punctuation artifacts caused by stripping filler clauses.
    protected = re.sub(r"\s+([,.!?;:])", r"\1", protected)
    protected = re.sub(r",\s*([.!?])", r"\1", protected)
    protected = re.sub(r"([.!?])\s*[,.!?;:]+", r"\1", protected)
    protected = re.sub(r"([.!?]\s+)[,.;:]+", r"\1", protected)
    protected = re.sub(r"^[\s,.;:!?]+", "", protected)
    protected = re.sub(r"[\s,;:-]+$", "", protected)
    protected = re.sub(r"\s+", " ", protected).strip()

    restored = _restore_quotes(protected, sentinels)

    sentences = _SENTENCE_SPLIT_RE.split(restored) if restored else []
    seen: set[str] = set()
    kept_word_sets: list[set[str]] = []
    kept: list[str] = []
    duplicate_count = 0
    stopwords = {
        "a", "again", "also", "an", "and", "are", "as", "at", "be", "by", "for",
        "from", "in", "is", "it", "just", "now", "of", "on", "or", "our", "that",
        "the", "this", "to", "too", "well", "with", "your",
    }

    for sentence in sentences:
        cleaned = sentence.strip()
        if not cleaned:
            continue
        normalized = re.sub(r"\s+", " ", cleaned).lower()
        content_words = {
            w for w in re.findall(r"[a-z0-9]+", normalized) if w not in stopwords
        }
        has_num_or_neg = bool(re.search(r"\d|\b(?:not|no|never)\b|n't\b", normalized))
        is_subset_dup = (
            len(content_words) >= 4
            and not has_num_or_neg
            and any(
                len(content_words & prev) >= max(4, math.ceil(0.85 * len(content_words)))
                for prev in kept_word_sets
            )
        )
        if normalized in seen or is_subset_dup:
            duplicate_count += 1
            removed_items.append(cleaned)
            continue
        seen.add(normalized)
        kept_word_sets.append(content_words)
        kept.append(cleaned)

    compressed_text = re.sub(r"\s+", " ", " ".join(kept)).strip()
    if (
        compressed_text
        and compressed_text[0].islower()
        and not re.match(r"^[a-z0-9]+[A-Z_./-]", compressed_text)
    ):
        compressed_text = compressed_text[0].upper() + compressed_text[1:]
    return CompressionResult(
        compressed_text=compressed_text,
        removed_items=removed_items,
        filler_phrases=filler_count,
        duplicate_sentences=duplicate_count,
    )


_COMPACT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bin\s+JSON\s+format\b", re.IGNORECASE), "JSON"),
    (re.compile(r"\bin\s+(?:a\s+)?markdown\s+table\b", re.IGNORECASE), "markdown table"),
    (re.compile(r"\bmain\s+benefits\s+of\b", re.IGNORECASE), "benefits of"),
    (re.compile(r"\bconcrete\s+examples\b", re.IGNORECASE), "examples"),
    (re.compile(r"\bkeep\s+at\s+least\b", re.IGNORECASE), "at least"),
    (re.compile(r"\bkeep\s+at\s+most\b", re.IGNORECASE), "at most"),
    (re.compile(r"\bkeep\s+it\s+concise\b[,.!?]*", re.IGNORECASE), ""),
    (re.compile(r"\bsummarize\s+the\b", re.IGNORECASE), "summarize"),
    (re.compile(r"\band\s+(?=at\s+least|at\s+most|not\b)", re.IGNORECASE), ""),
    (re.compile(r"\bmarketing\s+fluff\b", re.IGNORECASE), "fluff"),
)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+|,\s+")
_ARTICLE_RE = re.compile(r"\b(?:the|a|an|very|really|basically|actually)\b\s*", re.IGNORECASE)


def _dedupe_clauses(text: str) -> tuple[str, list[str]]:
    """Drop duplicate sentences or repeated sub-clauses while preserving order."""
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(text) if p.strip()]
    seen: set[str] = set()
    kept: list[str] = []
    removed: list[str] = []

    for part in parts:
        core = re.sub(r"^(?:and|also)\s+", "", part, flags=re.IGNORECASE).strip()
        norm = re.sub(r"[\s.!?,;:]+$", "", core.lower())
        norm = re.sub(r"\s+", " ", norm)
        if not norm:
            continue
        if norm in seen:
            removed.append(part)
            continue
        seen.add(norm)
        kept.append(part)

    joined = ". ".join(p.rstrip(". ") for p in kept)
    if joined and text.rstrip().endswith((".", "!", "?")):
        joined += text.rstrip()[-1]
    return re.sub(r"\s+", " ", joined).strip(), removed


def condense_to_budget(
    text: str,
    budget_tokens: int,
    encoding_name: str = "cl100k_base",
) -> tuple[str, list[str]]:
    """Aggressively condense compressed text to fit within budget_tokens.

    Applies clause deduplication, compact phrasing, filler article stripping, and
    only falls back to token trimming if still above budget.
    """
    if budget_tokens <= 0 or count_tokens(text, encoding_name=encoding_name) <= budget_tokens:
        return text, []

    removed: list[str] = []
    candidate, dup_clauses = _dedupe_clauses(text)
    removed.extend(dup_clauses)

    if count_tokens(candidate, encoding_name=encoding_name) <= budget_tokens:
        return candidate, removed

    # Apply compact phrasing rules sequentially until within budget.
    protected, sentinels = _protect_quotes(candidate)
    for pattern, replacement in _COMPACT_RULES:
        if count_tokens(_restore_quotes(protected, sentinels), encoding_name=encoding_name) <= budget_tokens:
            break
        if pattern.search(protected):
            protected = pattern.sub(replacement, protected)
            protected = re.sub(r"\s+([,.!?;:])", r"\1", protected)
            protected = re.sub(r"[,.]\s*([.!?])", r"\1", protected)
            protected = re.sub(r"\s+", " ", protected).strip()
            removed.append(f"compacted:{pattern.pattern}")

    candidate = _restore_quotes(protected, sentinels)
    if count_tokens(candidate, encoding_name=encoding_name) <= budget_tokens:
        return candidate, removed

    # Strip non-essential filler articles/adverbs if still over budget.
    protected, sentinels = _protect_quotes(candidate)
    stripped = _ARTICLE_RE.sub("", protected)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    candidate = _restore_quotes(stripped, sentinels)
    if count_tokens(candidate, encoding_name=encoding_name) <= budget_tokens:
        removed.append("stripped filler articles")
        return candidate, removed

    # Binary search tail trim in O(log N) to strictly respect budget_tokens.
    words = candidate.split()
    low, high, best = 0, len(words), 0
    while low <= high:
        mid = (low + high) // 2
        if mid == 0:
            low = 1
            continue
        if count_tokens(" ".join(words[:mid]), encoding_name=encoding_name) <= budget_tokens:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    trimmed = " ".join(words[:best]).rstrip(",;:")
    removed.append("trimmed tail to budget")
    return trimmed, removed
