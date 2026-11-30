"""Runtime settings loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped if stripped else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Configuration for TokenLens LLM providers and pricing."""

    llm_provider: str
    gemini_api_key: str
    gemini_cheap_model: str
    gemini_strong_model: str
    cheap_price_per_1k: float
    strong_price_per_1k: float


def get_settings() -> Settings:
    """Load configuration from environment variables with safe fallbacks."""
    load_dotenv()
    provider = _env_str("LLM_PROVIDER", "mock").lower()
    if provider not in {"mock", "gemini"}:
        provider = "mock"

    return Settings(
        llm_provider=provider,
        gemini_api_key=_env_str("GEMINI_API_KEY", ""),
        gemini_cheap_model=_env_str("GEMINI_CHEAP_MODEL", "gemini-3.5-flash-lite"),
        gemini_strong_model=_env_str("GEMINI_STRONG_MODEL", "gemini-3.8-flash"),
        cheap_price_per_1k=_env_float("CHEAP_PRICE_PER_1K", 0.0001),
        strong_price_per_1k=_env_float("STRONG_PRICE_PER_1K", 0.001),
    )
