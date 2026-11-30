"""Abstract base class for TokenLens LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Contract implemented by all TokenLens LLM backends."""

    @abstractmethod
    def generate(self, prompt: str, tier: str) -> str:
        """Generate a completion for the prompt using the selected model tier."""
