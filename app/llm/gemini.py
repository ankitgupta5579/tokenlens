"""Google Gemini LLM provider powered by the google-genai SDK."""

from __future__ import annotations

import logging
import os

from app.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """Invokes Google Gemini models configured via environment variables."""

    def __init__(
        self,
        api_key: str | None = None,
        cheap_model: str | None = None,
        strong_model: str | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.cheap_model = (
            cheap_model
            if cheap_model is not None
            else os.getenv("GEMINI_CHEAP_MODEL", "gemini-3.5-flash-lite")
        ).strip() or "gemini-3.5-flash-lite"
        self.strong_model = (
            strong_model
            if strong_model is not None
            else os.getenv("GEMINI_STRONG_MODEL", "gemini-3.8-flash")
        ).strip() or "gemini-3.8-flash"

    def generate(self, prompt: str, tier: str) -> str:
        """Generate text for the requested tier, returning a safe message on failure."""
        if not self.api_key:
            logger.warning("Gemini provider called without GEMINI_API_KEY configured")
            return (
                "Gemini provider fallback: GEMINI_API_KEY is not set. "
                "Configure GEMINI_API_KEY in .env or use LLM_PROVIDER=mock."
            )

        primary = self.strong_model if tier == "strong" else self.cheap_model
        candidates = [primary] if primary == self.cheap_model else [primary, self.cheap_model]
        last_error = "UnknownError"

        try:
            from google import genai

            client = genai.Client(api_key=self.api_key)
            for model_name in candidates:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    text = (getattr(response, "text", None) or "").strip()
                    if text:
                        return text
                except Exception as exc:  # noqa: BLE001 - fall back cleanly across tier models
                    last_error = type(exc).__name__
                    logger.warning("Gemini request failed for model=%s (%s)", model_name, last_error)
            return (
                f"Gemini provider fallback: call to '{primary}' failed "
                f"({last_error})."
            )
        except Exception as exc:  # noqa: BLE001 - never crash endpoint on external SDK errors
            logger.warning("Gemini client error for tier=%s (%s)", tier, type(exc).__name__)
            return (
                f"Gemini provider fallback: call to '{primary}' failed "
                f"({type(exc).__name__})."
            )
