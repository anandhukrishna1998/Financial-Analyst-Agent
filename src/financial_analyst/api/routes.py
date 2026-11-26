"""FastAPI route definitions, request/response models, and secret-safe execution."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from financial_analyst.agents.critic import build_advisory_brief
from financial_analyst.agents.graph import run_analysis, stream_analysis
from financial_analyst.config import ProviderName, Settings
from financial_analyst.connectors import MarketDataTool, WebResearchTool
from financial_analyst.llm.router import LLMRouter
from financial_analyst.quant import (
    analyze_risk,
    analyze_tax_opportunities,
    build_rebalance_plan,
    compute_movers,
    simulate_goals,
)
from financial_analyst.schemas.advisory import AdvisoryBrief, AskRequest, AskResponse
from financial_analyst.schemas.analysis import FullQuantAnalysis
from financial_analyst.schemas.portfolio import NonNegativeDecimal, PortfolioSnapshot

logger = logging.getLogger(__name__)

_VALID_PROVIDERS: frozenset[str] = frozenset({"google", "groq", "openai", "fake"})


class HealthResponse(BaseModel):
    """Service liveness and active LLM configuration status."""

    model_config = ConfigDict(extra="ignore")

    status: Literal["ok"] = "ok"
    llm_configured: bool
    provider: str
    model: str


class AnalyzePortfolioRequest(BaseModel):
    """Wrapped portfolio analysis request supporting optional ``add_eur``."""

    model_config = ConfigDict(extra="ignore")

    snapshot: PortfolioSnapshot
    add_eur: NonNegativeDecimal = Decimal("0.00")


class PortfolioAnalysisResponse(BaseModel):
    """Combined deterministic quant, structured advisory brief, and committee response."""

    model_config = ConfigDict(extra="ignore")

    quant: FullQuantAnalysis
    brief: AdvisoryBrief
    response: AskResponse


@dataclass(slots=True)
class AppServices:
    """In-memory service dependencies attached to ``app.state.services``."""

    settings: Settings
    llm_router: LLMRouter
    market_tool: MarketDataTool
    web_tool: WebResearchTool


def scrub_secrets(text: str, *secrets: str | None) -> str:
    """Replace any non-empty secret values in ``text`` with ``[REDACTED]``."""
    cleaned = text
    for secret in secrets:
        if secret:
            trimmed = secret.strip()
            if trimmed:
                cleaned = cleaned.replace(trimmed, "[REDACTED]")
    return cleaned


def collect_known_secrets(
    settings: Settings | None = None,
    *extra_secrets: str | None,
) -> list[str]:
    """Gather all sensitive secret strings that must never be logged or echoed."""
    secrets: list[str] = []
    if settings is not None:
        providers: tuple[ProviderName, ...] = ("google", "groq", "openai")
        for provider in providers:
            key = settings.get_api_key(provider)
            if key:
                secrets.append(key)
    for item in extra_secrets:
        if item and item.strip():
            secrets.append(item.strip())
    return secrets


def _normalize_api_key(raw_key: str | None) -> str | None:
    if raw_key is None:
        return None
    trimmed = raw_key.strip()
    return trimmed or None


def _parse_provider_header(raw_provider: str | None) -> ProviderName | None:
    if raw_provider is None:
        return None
    trimmed = raw_provider.strip().lower()
    if not trimmed:
        return None
    if trimmed not in _VALID_PROVIDERS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported X-LLM-Provider {trimmed!r}. "
                "Expected one of: google, groq, openai, fake."
            ),
        )
    return trimmed  # type: ignore[return-value]


def _validate_question(question: str) -> str:
    if not question.strip():
        raise HTTPException(
            status_code=422,
            detail="Field 'question' must not be empty or whitespace-only.",
        )
    return question


def _ensure_llm_configured(
    router: LLMRouter,
    provider_override: ProviderName | None,
    api_key_override: str | None,
) -> None:
    if not router.is_configured(
        provider=provider_override,
        api_key_override=api_key_override,
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "LLM provider is not configured. Provide X-LLM-Api-Key header or "
                "configure provider credentials on the server."
            ),
        )


def _get_services(request: Request) -> AppServices:
    return request.app.state.services  # type: ignore[no-any-return]


def build_full_quant_analysis(
    snapshot: PortfolioSnapshot,
    settings: Settings,
    *,
    add_eur: Decimal = Decimal("0.00"),
) -> FullQuantAnalysis:
    """Run all deterministic quant engines and aggregate warnings and data gaps."""
    risk = analyze_risk(snapshot, risk_free_rate_pct=settings.risk_free_rate_pct)
    movers_7d = compute_movers(snapshot, days=7)
    rebalance = build_rebalance_plan(snapshot, add_eur=add_eur)
    tax = analyze_tax_opportunities(snapshot)
    monte_carlo = simulate_goals(
        snapshot,
        annual_volatility=risk.annualized_volatility_pct,
        seed=42,
    )

    warnings: list[str] = list(tax.warnings)
    data_gaps: list[str] = []

    if risk.insufficient_history_assets:
        data_gaps.append(
            "Insufficient price history for: " + ", ".join(risk.insufficient_history_assets)
        )
    unreconciled = [h.asset for h in snapshot.holdings if h.reconciliation_status != "ok"]
    if unreconciled:
        data_gaps.append("Unreconciled holdings: " + ", ".join(sorted(set(unreconciled))))
    missing_cost = [h.asset for h in snapshot.holdings if h.cost_status != "ok"]
    if missing_cost:
        data_gaps.append("Incomplete cost basis for: " + ", ".join(sorted(set(missing_cost))))
    if not snapshot.tax.india_fy.complete:
        data_gaps.append("India FY tax ledger is marked incomplete.")
    if not snapshot.tax.calendar_eur.complete:
        data_gaps.append("EUR calendar tax ledger is marked incomplete.")

    return FullQuantAnalysis(
        as_of=snapshot.as_of,
        risk=risk,
        movers_7d=movers_7d,
        rebalance=rebalance,
        tax=tax,
        monte_carlo=monte_carlo,
        warnings=warnings,
        data_gaps=data_gaps,
    )


def _raise_sanitized_llm_error(
    exc: Exception,
    settings: Settings,
    raw_api_key: str | None,
) -> None:
    secrets = collect_known_secrets(settings, raw_api_key)
    safe_msg = scrub_secrets(str(exc), *secrets)
    logger.warning("LLM execution failed (%s): %s", type(exc).__name__, safe_msg)
    lower = safe_msg.lower()
    status_code = 503 if "no api key configured" in lower else 502
    raise HTTPException(
        status_code=status_code,
        detail=f"Upstream LLM request failed: {safe_msg}",
    ) from None


def build_router() -> APIRouter:
    """Create the read-only FastAPI router for health, ask, streaming, and portfolio audit."""
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        services = _get_services(request)
        provider = services.llm_router.resolve_provider()
        model = services.llm_router.resolve_model("reasoning", provider)
        return HealthResponse(
            status="ok",
            llm_configured=services.llm_router.is_configured(),
            provider=provider,
            model=model,
        )

    @router.post("/v1/ask", response_model=AskResponse)
    def ask(
        request: Request,
        payload: AskRequest,
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
        x_llm_provider: str | None = Header(default=None, alias="X-LLM-Provider"),
    ) -> AskResponse:
        services = _get_services(request)
        _validate_question(payload.question)
        api_key_override = _normalize_api_key(x_llm_api_key)
        provider_override = _parse_provider_header(x_llm_provider)
        _ensure_llm_configured(services.llm_router, provider_override, api_key_override)

        try:
            return run_analysis(
                snapshot=payload.snapshot,
                question=payload.question,
                mode=payload.mode,
                history=payload.history,
                api_key_override=api_key_override,
                provider_override=provider_override,
                add_eur=payload.add_eur,
                llm_router=services.llm_router,
                market_tool=services.market_tool,
                web_tool=services.web_tool,
                settings=services.settings,
            )
        except HTTPException:
            raise
        except Exception as exc:
            _raise_sanitized_llm_error(exc, services.settings, x_llm_api_key)
            raise  # unreachable; keeps mypy satisfied

    @router.post("/v1/ask/stream")
    async def ask_stream(
        request: Request,
        payload: AskRequest,
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
        x_llm_provider: str | None = Header(default=None, alias="X-LLM-Provider"),
    ) -> StreamingResponse:
        services = _get_services(request)
        _validate_question(payload.question)
        api_key_override = _normalize_api_key(x_llm_api_key)
        provider_override = _parse_provider_header(x_llm_provider)
        _ensure_llm_configured(services.llm_router, provider_override, api_key_override)
        secrets = collect_known_secrets(services.settings, x_llm_api_key)

        async def _event_stream() -> AsyncIterator[str]:
            try:
                async for event_payload in stream_analysis(
                    snapshot=payload.snapshot,
                    question=payload.question,
                    mode=payload.mode,
                    history=payload.history,
                    api_key_override=api_key_override,
                    provider_override=provider_override,
                    add_eur=payload.add_eur,
                    llm_router=services.llm_router,
                    market_tool=services.market_tool,
                    web_tool=services.web_tool,
                    settings=services.settings,
                ):
                    event_name = str(event_payload.get("event") or "node_update")
                    serialized = scrub_secrets(
                        json.dumps(event_payload, default=str),
                        *secrets,
                    )
                    yield f"event: {event_name}\ndata: {serialized}\n\n"
            except Exception as exc:
                safe_msg = scrub_secrets(str(exc), *secrets)
                logger.warning("SSE stream failed (%s): %s", type(exc).__name__, safe_msg)
                error_frame = json.dumps({"event": "error", "detail": safe_msg})
                yield f"event: error\ndata: {error_frame}\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @router.post("/v1/analyze/portfolio", response_model=PortfolioAnalysisResponse)
    def analyze_portfolio(
        request: Request,
        payload: AnalyzePortfolioRequest | PortfolioSnapshot,
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
        x_llm_provider: str | None = Header(default=None, alias="X-LLM-Provider"),
    ) -> PortfolioAnalysisResponse:
        services = _get_services(request)
        api_key_override = _normalize_api_key(x_llm_api_key)
        provider_override = _parse_provider_header(x_llm_provider)
        _ensure_llm_configured(services.llm_router, provider_override, api_key_override)

        if isinstance(payload, AnalyzePortfolioRequest):
            snapshot = payload.snapshot
            add_eur = payload.add_eur
        else:
            snapshot = payload
            add_eur = Decimal("0.00")

        quant = build_full_quant_analysis(snapshot, services.settings, add_eur=add_eur)

        try:
            response = run_analysis(
                snapshot=snapshot,
                question=(
                    "Run a comprehensive multi-agent portfolio audit covering risk, "
                    "rebalancing, tax optimization, and goal progress."
                ),
                mode="audit",
                api_key_override=api_key_override,
                provider_override=provider_override,
                add_eur=add_eur,
                llm_router=services.llm_router,
                market_tool=services.market_tool,
                web_tool=services.web_tool,
                settings=services.settings,
            )
        except HTTPException:
            raise
        except Exception as exc:
            _raise_sanitized_llm_error(exc, services.settings, x_llm_api_key)
            raise  # unreachable

        brief = response.structured_brief or build_advisory_brief(
            snapshot=snapshot,
            answer_text=response.answer,
            quant_findings={"risk": quant.risk.model_dump(mode="json")},
            tax_rebalance_findings={
                "rebalance": quant.rebalance.model_dump(mode="json"),
                "tax": quant.tax.model_dump(mode="json"),
            },
            market_findings={},
        )
        return PortfolioAnalysisResponse(quant=quant, brief=brief, response=response)

    return router


__all__ = [
    "AnalyzePortfolioRequest",
    "AppServices",
    "HealthResponse",
    "PortfolioAnalysisResponse",
    "build_full_quant_analysis",
    "build_router",
    "collect_known_secrets",
    "scrub_secrets",
]