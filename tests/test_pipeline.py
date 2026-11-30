"""Tests for TokenLensPipeline, router, budget guardian, attachments, and FastAPI endpoints."""

from __future__ import annotations

import json
import struct

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiProvider
from app.llm.mock import MockProvider
from app.main import app
from app.optimizer.budget import check_budget
from app.optimizer.router import choose_route
from app.pipeline import TokenLensPipeline
from app.schemas import CompareRequest


class _CountingProvider(LLMProvider):
    """Spy wrapper counting LLM calls to verify /v1/compare caching."""

    def __init__(self) -> None:
        self._inner = MockProvider()
        self.calls = 0

    def generate(self, prompt: str, tier: str) -> str:
        self.calls += 1
        return self._inner.generate(prompt, tier=tier)


def test_router_cheap_vs_strong() -> None:
    cheap_tier, cheap_reason = choose_route("Summarize this short paragraph.")
    strong_tier, strong_reason = choose_route("Analyze step by step how caching helps.")
    long_tier, _ = choose_route(" ".join(["word"] * 260))

    assert cheap_tier == "cheap"
    assert cheap_reason == "short and simple"
    assert strong_tier == "strong"
    assert "reasoning" in strong_reason
    assert long_tier == "strong"


def test_budget_exceeded_flag() -> None:
    assert check_budget(tokens=50, limit=0) == {"limit": 0, "exceeded": False}
    assert check_budget(tokens=50, limit=50) == {"limit": 50, "exceeded": False}
    assert check_budget(tokens=51, limit=50) == {"limit": 50, "exceeded": True}


def test_optimize_endpoint_returns_full_contract() -> None:
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "TokenLens" in ui_resp.text

    for route in ("/intelligence", "/optimizer", "/finops", "/logs", "/signin", "/ui/shared.js"):
        assert client.get(route).status_code == 200

    resp = client.post(
        "/v1/optimize",
        json={
            "prompt": (
                "I hope you are doing well! Please kindly summarize 3 benefits of caching "
                "in 40 words. Do not omit latency. Thank you in advance!"
            ),
            "model": "default",
            "budget_tokens": 10,
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    assert set(data.keys()) == {
        "optimized_prompt",
        "tokens_before",
        "tokens_after",
        "saving_pct",
        "cost_before",
        "cost_after",
        "waste",
        "meaning_check",
        "route_tier",
        "route_reason",
        "budget",
    }
    assert set(data["waste"].keys()) == {
        "filler_phrases",
        "duplicate_sentences",
        "tokens_wasted",
        "items",
    }
    assert set(data["meaning_check"].keys()) == {
        "numbers_kept",
        "negations_kept",
        "constraints_kept",
        "keyword_retention_pct",
        "verdict",
    }
    assert set(data["budget"].keys()) == {"limit", "exceeded"}
    assert data["tokens_after"] < data["tokens_before"]
    assert data["meaning_check"]["verdict"] == "safe"
    assert data["budget"] == {"limit": 10, "exceeded": True}


def test_compare_caches_by_prompt_hash_and_returns_contract() -> None:
    spy = _CountingProvider()
    settings = Settings(
        llm_provider="mock",
        gemini_api_key="",
        gemini_cheap_model="gemini-2.5-flash-lite",
        gemini_strong_model="gemini-2.5-flash",
        cheap_price_per_1k=0.0001,
        strong_price_per_1k=0.001,
    )
    pipeline = TokenLensPipeline(settings=settings, provider=spy)
    req = CompareRequest(
        prompt="Please kindly explain Python generators in 30 words. Thank you in advance!"
    )

    first = pipeline.compare(req)
    second = pipeline.compare(req)

    assert spy.calls == 2  # Once for original, once for optimized; cached on second call.
    assert first.verdict == "equivalent"
    assert first.similarity_pct >= 70.0
    assert second == first

    client = TestClient(app)
    api_resp = client.post("/v1/compare", json={"prompt": req.prompt})
    assert api_resp.status_code == 200
    assert set(api_resp.json().keys()) == {
        "answer_original",
        "answer_optimized",
        "similarity_pct",
        "tokens_original",
        "tokens_optimized",
        "verdict",
    }


def test_models_endpoint_and_model_specific_cost() -> None:
    client = TestClient(app)
    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    models = models_resp.json()
    model_ids = {m["id"] for m in models}
    assert {
        "default",
        "gpt-4o",
        "gpt-5",
        "gpt-6.2-astra",
        "gemini-2.5-flash",
        "gemini-3.8-flash",
        "gemini-4-argon",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "grok-4.7",
        "deepseek-v4-pro",
    }.issubset(model_ids)

    prompt = "I hope you are doing well! Please summarize 3 caching rules. Thank you in advance!"
    default_resp = client.post("/v1/optimize", json={"prompt": prompt, "model": "default"}).json()
    gpt4o_resp = client.post("/v1/optimize", json={"prompt": prompt, "model": "gpt-4o"}).json()

    assert gpt4o_resp["cost_before"] > default_resp["cost_before"]
    assert gpt4o_resp["cost_after"] < gpt4o_resp["cost_before"]


def test_context_trim_and_analytics_endpoints() -> None:
    client = TestClient(app)

    trim_resp = client.post(
        "/v1/context/trim",
        json={
            "messages": [
                {"role": "system", "content": "You are a concise helper."},
                {"role": "user", "content": "I hope you are doing well! Tell me about cooking pasta."},
                {"role": "assistant", "content": "Boil salted water for 8 minutes."},
                {"role": "user", "content": "Please explain Redis caching TTL best practices."},
            ],
            "max_tokens": 35,
            "model": "default",
        },
    )
    assert trim_resp.status_code == 200
    trimmed = trim_resp.json()
    assert trimmed["tokens_after"] <= trimmed["tokens_before"]
    assert trimmed["dropped_count"] >= 1
    assert trimmed["trimmed_messages"][0]["role"] == "system"
    assert "Redis" in trimmed["trimmed_messages"][-1]["content"]

    analytics_resp = client.get("/v1/analytics")
    assert analytics_resp.status_code == 200
    stats = analytics_resp.json()
    assert stats["total_requests"] >= 1
    assert stats["total_tokens_saved"] >= 0
    assert isinstance(stats["recent"], list)


def test_gemini_provider_missing_key_fallback() -> None:
    provider = GeminiProvider(api_key="", cheap_model="gemini-2.5-flash-lite")
    reply = provider.generate("Summarize caching.", tier="cheap")
    assert "GEMINI_API_KEY" in reply


def test_fit_budget_redefines_prompt_under_limit() -> None:
    client = TestClient(app)
    prompt = (
        "I hope you are doing well! I was wondering if you could please kindly summarize "
        "the 3 main benefits of caching in JSON format in 50 words. Do not include marketing "
        "fluff, and keep at least 2 concrete examples. As I mentioned earlier, keep it concise. "
        "Keep at least 2 concrete examples. Thank you in advance!"
    )

    exceeded_resp = client.post(
        "/v1/optimize",
        json={"prompt": prompt, "model": "gpt-5-nano", "budget_tokens": 30, "fit_budget": False},
    ).json()
    assert exceeded_resp["budget"] == {"limit": 30, "exceeded": True}

    fitted_resp = client.post(
        "/v1/optimize",
        json={"prompt": prompt, "model": "gpt-5-nano", "budget_tokens": 30, "fit_budget": True},
    ).json()
    assert fitted_resp["tokens_after"] <= 30
    assert fitted_resp["budget"] == {"limit": 30, "exceeded": False}
    assert "3" in fitted_resp["optimized_prompt"]
    assert "50" in fitted_resp["optimized_prompt"]
    assert "2" in fitted_resp["optimized_prompt"]


def test_optimize_files_handles_photo_video_and_json() -> None:
    client = TestClient(app)

    # Minimal PNG header with 1920x1080 dimensions in IHDR chunk.
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1920, 1080) + b"\x08\x02\x00\x00\x00"
    json_bytes = json.dumps({"a": 1, "b": [1, 2, 3]}, indent=4).encode("utf-8")
    video_bytes = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 512

    resp = client.post(
        "/v1/optimize/files",
        data={
            "prompt": "Please summarize the attached files. Thank you in advance!",
            "model": "gpt-5",
            "budget_tokens": "0",
            "fit_budget": "false",
            "media_meta": json.dumps([{"name": "clip.mp4", "duration_seconds": 10.0}]),
        },
        files=[
            ("files", ("photo.png", png_bytes, "image/png")),
            ("files", ("payload.json", json_bytes, "application/json")),
            ("files", ("clip.mp4", video_bytes, "video/mp4")),
        ],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert len(data["attachments"]) == 3
    by_name = {item["filename"]: item for item in data["attachments"]}
    assert by_name["photo.png"]["category"] == "image"
    assert by_name["photo.png"]["tokens_before"] > by_name["photo.png"]["tokens_after"]
    assert by_name["payload.json"]["category"] == "text"
    assert by_name["payload.json"]["tokens_after"] < by_name["payload.json"]["tokens_before"]
    assert by_name["clip.mp4"]["category"] == "video"
    assert by_name["clip.mp4"]["tokens_before"] > by_name["clip.mp4"]["tokens_after"]
    assert data["total_tokens_after"] < data["total_tokens_before"]


def test_generate_and_track_false_preview() -> None:
    client = TestClient(app)

    before_count = client.get("/v1/analytics").json()["total_requests"]
    preview_resp = client.post(
        "/v1/optimize",
        json={"prompt": "Please summarize caching.", "model": "default", "track": False},
    )
    assert preview_resp.status_code == 200
    after_preview_count = client.get("/v1/analytics").json()["total_requests"]
    assert after_preview_count == before_count

    gen_resp = client.post(
        "/v1/generate",
        json={"prompt": "Reply with one word: OK", "tier": "cheap"},
    )
    assert gen_resp.status_code == 200
    gen_data = gen_resp.json()
    assert set(gen_data.keys()) == {"reply", "route_tier", "route_reason", "provider"}
    assert len(gen_data["reply"]) > 0


def test_optimize_cache_respects_track_flag() -> None:
    local_pipeline = TokenLensPipeline(settings=Settings("mock", "", "x", "y", 0.0001, 0.001))
    from app.schemas import OptimizeRequest

    req_preview = OptimizeRequest(prompt="Please summarize Redis caching.", track=False)
    req_tracked = OptimizeRequest(prompt="Please summarize Redis caching.", track=True)

    r1 = local_pipeline.optimize(req_preview)
    assert local_pipeline.get_analytics().total_requests == 0

    r2 = local_pipeline.optimize(req_tracked)
    assert r1.optimized_prompt == r2.optimized_prompt
    assert local_pipeline.get_analytics().total_requests == 1


def test_attachment_compression_strips_comments_and_csv_padding() -> None:
    from app.optimizer.attachments import analyze_attachment

    py_src = b"# full line comment explaining config\nx = 1\n\n\n# another comment\ny = 2\n"
    py_res = analyze_attachment("script.py", py_src)
    assert py_res.tokens_after < py_res.tokens_before
    assert "# full line comment" not in (py_res.optimized_preview or "")

    csv_src = b"name ,  score ,  tier \n\nAlice ,  95 ,  pro \n"
    csv_res = analyze_attachment("scores.csv", csv_src)
    assert csv_res.tokens_after < csv_res.tokens_before
    assert "Alice,95,pro" in (csv_res.optimized_preview or "")
