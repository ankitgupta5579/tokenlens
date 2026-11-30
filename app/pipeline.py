"""Core TokenLens orchestration for prompt optimization and A/B comparison."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Lock

from app.config import Settings, get_settings
from app.llm import LLMProvider, get_provider
from app.optimizer.attachments import analyze_attachment
from app.optimizer.budget import check_budget
from app.optimizer.compressor import CompressionResult, compress, condense_to_budget
from app.optimizer.context import ContextMessageItem, trim_context
from app.optimizer.meaning import meaning_check
from app.optimizer.router import choose_route
from app.optimizer.tokens import count_tokens, estimate_cost, get_model_spec
from app.optimizer.waste import waste_report
from app.schemas import (
    AnalyticsEvent,
    AnalyticsResponse,
    AttachmentItem,
    BudgetStatus,
    CompareRequest,
    CompareResponse,
    ContextMessage,
    ContextTrimRequest,
    ContextTrimResponse,
    GenerateRequest,
    GenerateResponse,
    MeaningCheck,
    OptimizeRequest,
    OptimizeResponse,
    OptimizeWithFilesResponse,
    WasteReport,
)

logger = logging.getLogger(__name__)
_WORD_SET_RE = re.compile(r"[a-z0-9]+")


def _jaccard_similarity_pct(text_a: str, text_b: str) -> float:
    words_a = set(_WORD_SET_RE.findall(text_a.lower()))
    words_b = set(_WORD_SET_RE.findall(text_b.lower()))
    if not words_a and not words_b:
        return 100.0
    union = words_a | words_b
    if not union:
        return 100.0
    return round((len(words_a & words_b) / len(union)) * 100.0, 1)


class TokenLensPipeline:
    """Coordinates compression, waste analysis, meaning checks, routing, budget, and A/B lab."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider or get_provider(self.settings)
        self._compare_cache: dict[str, CompareResponse] = {}
        self._optimize_cache: OrderedDict[tuple[str, str, int, bool], OptimizeResponse] = OrderedDict()
        self._cache_lock = Lock()
        self._stats_lock = Lock()
        self._total_requests = 0
        self._total_tokens_before = 0
        self._total_tokens_after = 0
        self._total_cost_saved = 0.0
        self._recent_events: deque[AnalyticsEvent] = deque(maxlen=50)

    def _record_analytics(self, request: OptimizeRequest, res: OptimizeResponse) -> None:
        """Record metadata-only analytics for tracked optimization runs."""
        if not request.track:
            return
        tokens_saved = max(0, res.tokens_before - res.tokens_after)
        cost_saved = round(max(0.0, res.cost_before - res.cost_after), 8)
        with self._stats_lock:
            self._total_requests += 1
            self._total_tokens_before += res.tokens_before
            self._total_tokens_after += res.tokens_after
            self._total_cost_saved = round(self._total_cost_saved + cost_saved, 8)
            self._recent_events.appendleft(
                AnalyticsEvent(
                    timestamp=datetime.now(UTC).isoformat(),
                    model=request.model,
                    tokens_before=res.tokens_before,
                    tokens_after=res.tokens_after,
                    tokens_saved=tokens_saved,
                    cost_saved=cost_saved,
                    route_tier=res.route_tier,
                    verdict=res.meaning_check.verdict,
                    filler_phrases=res.waste.filler_phrases,
                    duplicate_sentences=res.waste.duplicate_sentences,
                    budget_exceeded=res.budget.exceeded,
                )
            )

    def optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        """Optimize a prompt and return token, cost, waste, meaning, route, and budget metrics."""
        cache_key = (request.prompt, request.model, request.budget_tokens, request.fit_budget)
        with self._cache_lock:
            cached = self._optimize_cache.get(cache_key)
            if cached is not None:
                self._optimize_cache.move_to_end(cache_key)
        if cached is not None:
            self._record_analytics(request, cached)
            return cached

        original = request.prompt
        compression = compress(original)
        optimized = compression.compressed_text

        model_spec = get_model_spec(request.model)
        encoding_name = model_spec.encoding if model_spec is not None else "cl100k_base"

        if (
            request.fit_budget
            and request.budget_tokens > 0
            and count_tokens(optimized, encoding_name=encoding_name) > request.budget_tokens
        ):
            fitted_text, extra_removed = condense_to_budget(
                optimized,
                budget_tokens=request.budget_tokens,
                encoding_name=encoding_name,
            )
            optimized = fitted_text
            compression = CompressionResult(
                compressed_text=fitted_text,
                removed_items=[*compression.removed_items, *extra_removed],
                filler_phrases=compression.filler_phrases,
                duplicate_sentences=compression.duplicate_sentences,
            )

        tokens_before = count_tokens(original, encoding_name=encoding_name)
        tokens_after = count_tokens(optimized, encoding_name=encoding_name)
        if tokens_before > 0:
            saving_pct = round(((tokens_before - tokens_after) / tokens_before) * 100.0, 1)
        else:
            saving_pct = 0.0

        waste_summary = waste_report(original, compression, encoding_name=encoding_name)
        meaning_result = meaning_check(original, optimized)
        tier, reason = choose_route(optimized)

        if model_spec is not None:
            cost_before = estimate_cost(tokens_before, model_spec.input_price_per_1k)
            cost_after = estimate_cost(tokens_after, model_spec.input_price_per_1k)
        else:
            cost_before = estimate_cost(tokens_before, self.settings.strong_price_per_1k)
            tier_price = (
                self.settings.strong_price_per_1k
                if tier == "strong"
                else self.settings.cheap_price_per_1k
            )
            cost_after = estimate_cost(tokens_after, tier_price)
        budget_info = check_budget(tokens_after, request.budget_tokens)

        logger.info(
            "optimize complete: tokens_before=%d tokens_after=%d tier=%s verdict=%s",
            tokens_before,
            tokens_after,
            tier,
            meaning_result.verdict,
        )

        result = OptimizeResponse(
            optimized_prompt=optimized,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            saving_pct=saving_pct,
            cost_before=cost_before,
            cost_after=cost_after,
            waste=WasteReport(
                filler_phrases=waste_summary.filler_phrases,
                duplicate_sentences=waste_summary.duplicate_sentences,
                tokens_wasted=waste_summary.tokens_wasted,
                items=waste_summary.items,
            ),
            meaning_check=MeaningCheck(
                numbers_kept=meaning_result.numbers_kept,
                negations_kept=meaning_result.negations_kept,
                constraints_kept=meaning_result.constraints_kept,
                keyword_retention_pct=meaning_result.keyword_retention_pct,
                verdict=meaning_result.verdict,
            ),
            route_tier=tier,
            route_reason=reason,
            budget=BudgetStatus(
                limit=int(budget_info["limit"]),
                exceeded=bool(budget_info["exceeded"]),
            ),
        )
        with self._cache_lock:
            self._optimize_cache[cache_key] = result
            if len(self._optimize_cache) > 256:
                self._optimize_cache.popitem(last=False)
        self._record_analytics(request, result)
        return result

    def compare(self, request: CompareRequest) -> CompareResponse:
        """Run original and optimized prompts through the LLM and compare output equivalence."""
        prompt_hash = hashlib.sha256(request.prompt.encode("utf-8")).hexdigest()
        with self._cache_lock:
            cached = self._compare_cache.get(prompt_hash)
        if cached is not None:
            logger.info("compare cache hit (%d original tokens)", cached.tokens_original)
            return cached

        compression = compress(request.prompt)
        optimized = compression.compressed_text

        tokens_original = count_tokens(request.prompt)
        tokens_optimized = count_tokens(optimized)
        tier, _ = choose_route(optimized)

        with ThreadPoolExecutor(max_workers=2) as pool:
            orig_future = pool.submit(self.provider.generate, request.prompt, tier)
            opt_future = pool.submit(self.provider.generate, optimized, tier)
            answer_original = orig_future.result()
            answer_optimized = opt_future.result()

        similarity_pct = _jaccard_similarity_pct(answer_original, answer_optimized)
        verdict = "equivalent" if similarity_pct >= 70.0 else "differs"

        result = CompareResponse(
            answer_original=answer_original,
            answer_optimized=answer_optimized,
            similarity_pct=similarity_pct,
            tokens_original=tokens_original,
            tokens_optimized=tokens_optimized,
            verdict=verdict,
        )

        with self._cache_lock:
            self._compare_cache[prompt_hash] = result

        logger.info(
            "compare complete: tokens_orig=%d tokens_opt=%d similarity=%.1f verdict=%s",
            tokens_original,
            tokens_optimized,
            similarity_pct,
            verdict,
        )
        return result

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Send an optimized prompt to the configured LLM provider using auto or explicit tier."""
        routed_tier, reason = choose_route(request.prompt)
        tier = request.tier or routed_tier
        reply = self.provider.generate(request.prompt, tier=tier)
        logger.info("generate complete: provider=%s tier=%s", self.settings.llm_provider, tier)
        return GenerateResponse(
            reply=reply,
            route_tier=tier,
            route_reason=reason,
            provider=self.settings.llm_provider,
        )

    def trim_context_messages(self, request: ContextTrimRequest) -> ContextTrimResponse:
        """Trim conversation history using the adaptive context manager."""
        model_spec = get_model_spec(request.model)
        encoding_name = model_spec.encoding if model_spec is not None else "cl100k_base"
        items = [ContextMessageItem(role=m.role, content=m.content) for m in request.messages]
        res = trim_context(items, max_tokens=request.max_tokens, encoding_name=encoding_name)

        logger.info(
            "context trim complete: tokens_before=%d tokens_after=%d dropped=%d",
            res.tokens_before,
            res.tokens_after,
            res.dropped_count,
        )

        return ContextTrimResponse(
            trimmed_messages=[
                ContextMessage(role=m.role, content=m.content) for m in res.trimmed_messages
            ],
            tokens_before=res.tokens_before,
            tokens_after=res.tokens_after,
            saving_pct=res.saving_pct,
            dropped_count=res.dropped_count,
        )

    def get_analytics(self) -> AnalyticsResponse:
        """Return aggregate optimization metrics and recent metadata-only events."""
        with self._stats_lock:
            total_saved = max(0, self._total_tokens_before - self._total_tokens_after)
            avg_saving = (
                round((total_saved / self._total_tokens_before) * 100.0, 1)
                if self._total_tokens_before > 0
                else 0.0
            )
            return AnalyticsResponse(
                total_requests=self._total_requests,
                total_tokens_before=self._total_tokens_before,
                total_tokens_after=self._total_tokens_after,
                total_tokens_saved=total_saved,
                total_cost_saved=self._total_cost_saved,
                avg_saving_pct=avg_saving,
                recent=list(self._recent_events),
            )

    def optimize_with_files(
        self,
        request: OptimizeRequest,
        files_data: list[tuple[str, bytes, str, dict[str, int | float | None]]],
    ) -> OptimizeWithFilesResponse:
        """Optimize a prompt alongside uploaded photos, videos, audio, code, or docs."""
        prompt_result = self.optimize(request)
        model_spec = get_model_spec(request.model)
        encoding_name = model_spec.encoding if model_spec is not None else "cl100k_base"

        attachment_items: list[AttachmentItem] = []
        for filename, content, content_type, meta in files_data:
            raw_w = meta.get("width")
            raw_h = meta.get("height")
            raw_d = meta.get("duration_seconds")
            analysis = analyze_attachment(
                filename=filename,
                content=content,
                content_type=content_type,
                encoding_name=encoding_name,
                width=int(raw_w) if raw_w else None,
                height=int(raw_h) if raw_h else None,
                duration_seconds=float(raw_d) if raw_d else None,
            )
            attachment_items.append(
                AttachmentItem(
                    filename=analysis.filename,
                    category=analysis.category,
                    size_bytes=analysis.size_bytes,
                    tokens_before=analysis.tokens_before,
                    tokens_after=analysis.tokens_after,
                    saving_pct=analysis.saving_pct,
                    detail=analysis.detail,
                    tip=analysis.tip,
                    optimized_preview=analysis.optimized_preview,
                )
            )

        att_before = sum(item.tokens_before for item in attachment_items)
        att_after = sum(item.tokens_after for item in attachment_items)
        total_before = prompt_result.tokens_before + att_before
        total_after = prompt_result.tokens_after + att_after
        total_saving_pct = (
            round(((total_before - total_after) / total_before) * 100.0, 1)
            if total_before > 0
            else 0.0
        )

        if model_spec is not None:
            total_cost_before = estimate_cost(total_before, model_spec.input_price_per_1k)
            total_cost_after = estimate_cost(total_after, model_spec.input_price_per_1k)
        else:
            total_cost_before = estimate_cost(total_before, self.settings.strong_price_per_1k)
            tier_price = (
                self.settings.strong_price_per_1k
                if prompt_result.route_tier == "strong"
                else self.settings.cheap_price_per_1k
            )
            total_cost_after = estimate_cost(total_after, tier_price)

        budget_info = check_budget(total_after, request.budget_tokens)
        logger.info(
            "optimize_with_files complete: attachments=%d total_before=%d total_after=%d",
            len(attachment_items),
            total_before,
            total_after,
        )

        return OptimizeWithFilesResponse(
            prompt_result=prompt_result,
            attachments=attachment_items,
            total_tokens_before=total_before,
            total_tokens_after=total_after,
            total_saving_pct=total_saving_pct,
            total_cost_before=total_cost_before,
            total_cost_after=total_cost_after,
            budget=BudgetStatus(
                limit=int(budget_info["limit"]),
                exceeded=bool(budget_info["exceeded"]),
            ),
        )
