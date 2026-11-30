"""LLM provider interfaces and implementations."""

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiProvider
from app.llm.mock import MockProvider


def get_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider from runtime settings."""
    if settings.llm_provider == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            cheap_model=settings.gemini_cheap_model,
            strong_model=settings.gemini_strong_model,
        )
    return MockProvider()


__all__ = ["GeminiProvider", "LLMProvider", "MockProvider", "get_provider"]
