"""Token counting, model pricing catalog, and cost estimation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and estimated input token pricing for a selectable target model."""

    id: str
    name: str
    provider: str
    input_price_per_1k: float
    encoding: str
    note: str


# Reference input token prices (USD per 1K tokens) across major providers.
MODEL_CATALOG: tuple[ModelSpec, ...] = (
    # Google (Gemini)
    ModelSpec(
        id="gemini-2.5-flash",
        name="Gemini 2.5 Flash",
        provider="Google",
        input_price_per_1k=0.00015,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="gemini-3.5-flash-lite",
        name="Gemini 3.5 Flash-Lite",
        provider="Google",
        input_price_per_1k=0.00025,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="gemini-3.8-flash",
        name="Gemini 3.8 Flash",
        provider="Google",
        input_price_per_1k=0.00075,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="gemini-2.5-pro",
        name="Gemini 2.5 Pro",
        provider="Google",
        input_price_per_1k=0.00125,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="gemini-3.1-pro",
        name="Gemini 3.1 Pro",
        provider="Google",
        input_price_per_1k=0.002,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="gemini-4-argon",
        name="Gemini 4 Argon",
        provider="Google",
        input_price_per_1k=0.002,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    # OpenAI (ChatGPT)
    ModelSpec(
        id="gpt-5-nano",
        name="GPT-5 Nano",
        provider="OpenAI",
        input_price_per_1k=0.00005,
        encoding="o200k_base",
        note="o200k_base exact",
    ),
    ModelSpec(
        id="gpt-4o-mini",
        name="GPT-4o mini",
        provider="OpenAI",
        input_price_per_1k=0.00015,
        encoding="o200k_base",
        note="o200k_base exact",
    ),
    ModelSpec(
        id="gpt-5",
        name="GPT-5",
        provider="OpenAI",
        input_price_per_1k=0.00125,
        encoding="o200k_base",
        note="o200k_base exact",
    ),
    ModelSpec(
        id="gpt-4.1",
        name="GPT-4.1",
        provider="OpenAI",
        input_price_per_1k=0.002,
        encoding="o200k_base",
        note="o200k_base exact",
    ),
    ModelSpec(
        id="gpt-4o",
        name="GPT-4o",
        provider="OpenAI",
        input_price_per_1k=0.0025,
        encoding="o200k_base",
        note="o200k_base exact",
    ),
    ModelSpec(
        id="gpt-5.4-pro",
        name="GPT-5.4 Pro",
        provider="OpenAI",
        input_price_per_1k=0.0025,
        encoding="o200k_base",
        note="o200k_base exact",
    ),
    ModelSpec(
        id="gpt-6.2-astra",
        name="GPT-6.2 Astra",
        provider="OpenAI",
        input_price_per_1k=0.008,
        encoding="o200k_base",
        note="o200k_base exact",
    ),
    # Anthropic (Claude)
    ModelSpec(
        id="claude-haiku-5-5",
        name="Claude Haiku 5.5",
        provider="Anthropic",
        input_price_per_1k=0.0001,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="claude-sonnet-5-5",
        name="Claude Sonnet 5.5",
        provider="Anthropic",
        input_price_per_1k=0.002,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="claude-opus-5-5",
        name="Claude Opus 5.5",
        provider="Anthropic",
        input_price_per_1k=0.004,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="claude-fable-5-2",
        name="Claude Fable 5.2",
        provider="Anthropic",
        input_price_per_1k=0.008,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    # xAI (Grok)
    ModelSpec(
        id="grok-build-0.1",
        name="Grok Build 0.1",
        provider="xAI",
        input_price_per_1k=0.001,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="grok-4.3",
        name="Grok 4.3",
        provider="xAI",
        input_price_per_1k=0.00125,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="grok-4.7",
        name="Grok 4.7",
        provider="xAI",
        input_price_per_1k=0.002,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    # DeepSeek, Mistral & Meta Llama
    ModelSpec(
        id="deepseek-flash",
        name="DeepSeek Flash",
        provider="DeepSeek",
        input_price_per_1k=0.00015,
        encoding="cl100k_base",
        note="cl100k_base approx (off-peak)",
    ),
    ModelSpec(
        id="deepseek-v4-pro",
        name="DeepSeek V4 Pro",
        provider="DeepSeek",
        input_price_per_1k=0.00066,
        encoding="cl100k_base",
        note="cl100k_base approx (off-peak)",
    ),
    ModelSpec(
        id="mistral-large-4",
        name="Mistral Large 4",
        provider="Mistral",
        input_price_per_1k=0.0005,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
    ModelSpec(
        id="llama-4-maverick",
        name="Llama 4 Maverick",
        provider="Meta",
        input_price_per_1k=0.0002,
        encoding="cl100k_base",
        note="cl100k_base approx",
    ),
)

_MODEL_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODEL_CATALOG}


def get_model_spec(model_id: str) -> ModelSpec | None:
    """Return ModelSpec for a known model identifier, or None for 'default'/unknown."""
    return _MODEL_BY_ID.get(model_id.strip().lower())


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str):
    import tiktoken

    return tiktoken.get_encoding(encoding_name)


@lru_cache(maxsize=1024)
def _count_tokens_cached(text: str, encoding_name: str) -> int:
    try:
        encoding = _get_encoding(encoding_name)
        return len(encoding.encode(text))
    except Exception:  # noqa: BLE001 - intentional fallback when tiktoken encoding is unavailable
        return max(1, len(text) // 4)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens via tiktoken with an LRU cache and len(text)//4 fallback."""
    if not text:
        return 0
    if len(text) <= 8192:
        return _count_tokens_cached(text, encoding_name)
    try:
        encoding = _get_encoding(encoding_name)
        return len(encoding.encode(text))
    except Exception:  # noqa: BLE001 - intentional fallback when tiktoken encoding is unavailable
        return max(1, len(text) // 4)


def estimate_cost(tokens: int, price_per_1k: float) -> float:
    """Estimate USD cost for a token count at the given per-1K token price."""
    if tokens <= 0 or price_per_1k <= 0:
        return 0.0
    return round((tokens * price_per_1k) / 1000.0, 8)
