"""Token budget guardian."""

from __future__ import annotations


def check_budget(tokens: int, limit: int) -> dict[str, int | bool]:
    """Check whether token count exceeds limit; a limit <= 0 means no limit."""
    normalized_limit = max(0, limit)
    if normalized_limit == 0:
        return {"limit": 0, "exceeded": False}
    return {"limit": normalized_limit, "exceeded": tokens > normalized_limit}
