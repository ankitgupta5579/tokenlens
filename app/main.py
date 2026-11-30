"""FastAPI application entrypoint for TokenLens."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse

from app.config import get_settings
from app.optimizer.tokens import MODEL_CATALOG
from app.pipeline import TokenLensPipeline
from app.schemas import (
    AnalyticsResponse,
    CompareRequest,
    CompareResponse,
    ContextTrimRequest,
    ContextTrimResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    OptimizeRequest,
    OptimizeResponse,
    OptimizeWithFilesResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

_BASE_DIR = Path(__file__).resolve().parent.parent
_UI_DIR = _BASE_DIR / "ui"
_UI_INDEX = _UI_DIR / "index.html"
_SAMPLES_FILE = _BASE_DIR / "samples" / "prompts.json"

app = FastAPI(
    title="TokenLens",
    description="Prompt optimization studio that cuts LLM token costs and verifies meaning.",
    version="0.1.0",
)

app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = TokenLensPipeline()


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the TokenLens Playground UI."""
    return FileResponse(_UI_INDEX)


@app.get("/intelligence", include_in_schema=False)
def serve_intelligence() -> FileResponse:
    """Serve the Token Intelligence Engine UI."""
    return FileResponse(_UI_DIR / "intelligence.html")


@app.get("/optimizer", include_in_schema=False)
def serve_optimizer() -> FileResponse:
    """Serve the Optimizer & AI Response UI."""
    return FileResponse(_UI_DIR / "optimizer.html")


@app.get("/finops", include_in_schema=False)
def serve_finops() -> FileResponse:
    """Serve the Clean View & Deep FinOps Analytics UI."""
    return FileResponse(_UI_DIR / "finops.html")


@app.get("/logs", include_in_schema=False)
def serve_logs() -> FileResponse:
    """Serve the Activity Logs UI."""
    return FileResponse(_UI_DIR / "logs.html")


@app.get("/signin", include_in_schema=False)
def serve_signin() -> FileResponse:
    """Serve the TokenLens Sign In UI."""
    return FileResponse(_UI_DIR / "signin.html")


@app.get("/ui/shared.js", include_in_schema=False)
def serve_shared_js() -> FileResponse:
    """Serve shared frontend integration helpers."""
    return FileResponse(_UI_DIR / "shared.js", media_type="application/javascript")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.get("/v1/samples", include_in_schema=False)
def list_samples() -> list[dict[str, Any]]:
    """Return sample verbose prompts for quick frontend testing."""
    if not _SAMPLES_FILE.exists():
        return []
    return json.loads(_SAMPLES_FILE.read_text(encoding="utf-8"))


@app.get("/v1/models", include_in_schema=False)
def list_models() -> list[dict[str, Any]]:
    """Return selectable target models and reference input pricing for cost comparisons."""
    settings = get_settings()
    models: list[dict[str, Any]] = [
        {
            "id": "default",
            "name": "Auto Router (Config Tier Pricing)",
            "provider": "Gateway",
            "input_price_per_1k": settings.cheap_price_per_1k,
            "baseline_price_per_1k": settings.strong_price_per_1k,
            "encoding": "cl100k_base",
            "note": "cheap/strong tier routing",
        }
    ]
    for spec in MODEL_CATALOG:
        models.append(
            {
                "id": spec.id,
                "name": spec.name,
                "provider": spec.provider,
                "input_price_per_1k": spec.input_price_per_1k,
                "baseline_price_per_1k": spec.input_price_per_1k,
                "encoding": spec.encoding,
                "note": spec.note,
            }
        )
    return models


@app.post("/v1/optimize", response_model=OptimizeResponse)
def optimize(request: OptimizeRequest) -> OptimizeResponse:
    """Compress a prompt and compute token, cost, waste, meaning, route, and budget metrics."""
    return pipeline.optimize(request)


@app.post("/v1/optimize/files", response_model=OptimizeWithFilesResponse)
async def optimize_files(
    prompt: str = Form(default=""),
    model: str = Form(default="default"),
    budget_tokens: int = Form(default=0),
    fit_budget: bool = Form(default=False),
    track: bool = Form(default=True),
    media_meta: str = Form(default="[]"),
    files: list[UploadFile] = File(default=[]),  # noqa: B008
) -> OptimizeWithFilesResponse:
    """Analyze and optimize a prompt together with uploaded photos, videos, audio, or files."""
    try:
        parsed_meta = json.loads(media_meta)
        meta_by_name = {
            str(item.get("name", "")): item
            for item in parsed_meta
            if isinstance(item, dict)
        }
    except json.JSONDecodeError:
        meta_by_name = {}

    files_data: list[tuple[str, bytes, str, dict[str, int | float | None]]] = []
    for upload in files:
        content = await upload.read()
        filename = upload.filename or "attachment"
        files_data.append(
            (
                filename,
                content,
                upload.content_type or "",
                meta_by_name.get(filename, {}),
            )
        )

    req = OptimizeRequest(
        prompt=prompt,
        model=model,
        budget_tokens=max(0, budget_tokens),
        fit_budget=fit_budget,
        track=track,
    )
    return pipeline.optimize_with_files(req, files_data)


@app.post("/v1/compare", response_model=CompareResponse)
def compare(request: CompareRequest) -> CompareResponse:
    """Run original and optimized prompts side by side and score output similarity."""
    return pipeline.compare(request)


@app.post("/v1/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    """Send an optimized prompt to the configured LLM provider and return the reply."""
    return pipeline.generate(request)


@app.post("/v1/context/trim", response_model=ContextTrimResponse)
def context_trim(request: ContextTrimRequest) -> ContextTrimResponse:
    """Adaptively compress and trim multi-turn conversation context within a token limit."""
    return pipeline.trim_context_messages(request)


@app.get("/v1/analytics", response_model=AnalyticsResponse)
def analytics() -> AnalyticsResponse:
    """Return aggregate token/cost savings and recent optimization metadata."""
    return pipeline.get_analytics()
