"""Rule-based model tier router."""

from __future__ import annotations

import re
from typing import Literal, NamedTuple

_WORD_LIMIT = 250
_REASONING_HINT_RE = re.compile(
    r"\b(analyze|step\s+by\s+step|compare|debug|write\s+code|legal|plan)\b",
    re.IGNORECASE,
)


class Route(NamedTuple):
    """Routing decision specifying model tier and reason."""

    tier: Literal["cheap", "strong"]
    reason: str


def choose_route(prompt: str) -> Route:
    """Route to 'strong' if over 250 words or reasoning hints appear; otherwise 'cheap'."""
    word_count = len(prompt.split())
    if word_count > _WORD_LIMIT:
        return Route(tier="strong", reason=f"long prompt ({word_count} words)")

    match = _REASONING_HINT_RE.search(prompt)
    if match:
        hint = re.sub(r"\s+", " ", match.group(1).lower())
        return Route(tier="strong", reason=f"reasoning hint ({hint})")

    return Route(tier="cheap", reason="short and simple")
