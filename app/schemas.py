"""Pydantic v2 request and response schemas for TokenLens."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OptimizeRequest(BaseModel):
    """Request payload for POST /v1/optimize."""

    prompt: str = Field(..., description="Original prompt text to analyze and compress.")
    model: str = Field(default="default", description="Target model identifier.")
    budget_tokens: int = Field(
        default=0,
        ge=0,
        description="Optional token budget limit (0 means no limit).",
    )
    fit_budget: bool = Field(
        default=False,
        description="When true and budget_tokens > 0, condense prompt further to fit under budget.",
    )
    track: bool = Field(
        default=True,
        description="Whether to record this optimization run in session analytics.",
    )


class WasteReport(BaseModel):
    """Breakdown of redundant phrases and duplicate sentences removed."""

    filler_phrases: int
    duplicate_sentences: int
    tokens_wasted: int
    items: list[str]


class MeaningCheck(BaseModel):
    """Heuristic meaning-preservation indicators comparing original vs optimized prompt."""

    numbers_kept: bool
    negations_kept: bool
    constraints_kept: bool
    keyword_retention_pct: float
    verdict: Literal["safe", "review"]


class BudgetStatus(BaseModel):
    """Budget guardian evaluation for optimized prompt tokens."""

    limit: int
    exceeded: bool


class OptimizeResponse(BaseModel):
    """Response payload for POST /v1/optimize."""

    optimized_prompt: str
    tokens_before: int
    tokens_after: int
    saving_pct: float
    cost_before: float
    cost_after: float
    waste: WasteReport
    meaning_check: MeaningCheck
    route_tier: Literal["cheap", "strong"]
    route_reason: str
    budget: BudgetStatus


class CompareRequest(BaseModel):
    """Request payload for POST /v1/compare."""

    prompt: str = Field(..., description="Original prompt to A/B test against its optimized form.")


class CompareResponse(BaseModel):
    """Response payload for POST /v1/compare."""

    answer_original: str
    answer_optimized: str
    similarity_pct: float
    tokens_original: int
    tokens_optimized: int
    verdict: Literal["equivalent", "differs"]


class GenerateRequest(BaseModel):
    """Request payload for POST /v1/generate."""

    prompt: str = Field(..., description="Optimized prompt to send to the configured LLM.")
    tier: Literal["cheap", "strong"] | None = Field(
        default=None,
        description="Optional tier override; auto-routed when omitted.",
    )


class GenerateResponse(BaseModel):
    """Response payload for POST /v1/generate."""

    reply: str
    route_tier: Literal["cheap", "strong"]
    route_reason: str
    provider: str


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok"] = "ok"


class ContextMessage(BaseModel):
    """Single message in a multi-turn conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class ContextTrimRequest(BaseModel):
    """Request payload for POST /v1/context/trim."""

    messages: list[ContextMessage]
    max_tokens: int = Field(default=500, ge=0, description="Target max tokens (0 = compress only).")
    model: str = Field(default="default", description="Target model for token counting.")


class ContextTrimResponse(BaseModel):
    """Response payload for POST /v1/context/trim."""

    trimmed_messages: list[ContextMessage]
    tokens_before: int
    tokens_after: int
    saving_pct: float
    dropped_count: int


class AnalyticsEvent(BaseModel):
    """Metadata-only summary of a single optimization run (no raw prompt stored)."""

    timestamp: str
    model: str
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    cost_saved: float
    route_tier: Literal["cheap", "strong"]
    verdict: Literal["safe", "review"]
    filler_phrases: int = 0
    duplicate_sentences: int = 0
    budget_exceeded: bool = False


class AnalyticsResponse(BaseModel):
    """Aggregate optimization metrics for the dashboard."""

    total_requests: int
    total_tokens_before: int
    total_tokens_after: int
    total_tokens_saved: int
    total_cost_saved: float
    avg_saving_pct: float
    recent: list[AnalyticsEvent]


class AttachmentItem(BaseModel):
    """Token analysis summary for a single uploaded photo, video, audio, or document."""

    filename: str
    category: str
    size_bytes: int
    tokens_before: int
    tokens_after: int
    saving_pct: float
    detail: str
    tip: str
    optimized_preview: str | None = None


class OptimizeWithFilesResponse(BaseModel):
    """Combined prompt + attachment optimization response."""

    prompt_result: OptimizeResponse
    attachments: list[AttachmentItem]
    total_tokens_before: int
    total_tokens_after: int
    total_saving_pct: float
    total_cost_before: float
    total_cost_after: float
    budget: BudgetStatus
