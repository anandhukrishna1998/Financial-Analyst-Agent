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
from financial_analyst.config import (
    ProviderName,
    Settings,
    collect_known_secrets,
    scrub_secrets,
)
from financial_analyst.connectors import MarketDataTool, WebResearchTool, resolve_yahoo_symbol
from financial_analyst.llm.router import LLMRouter
from financial_analyst.quant import (
    analyze_benchmarks,
    analyze_risk,
    analyze_tax_opportunities,
    build_rebalance_plan,
    compute_movers,
    run_stress_scenario,
    run_stress_suite,
    screen_underweight_candidates,
    simulate_goals,
)
from financial_analyst.schemas.advisory import AdvisoryBrief, AskRequest, AskResponse
from financial_analyst.schemas.analysis import (
    FullQuantAnalysis,
    ScenarioResult,
    ScenarioShock,
)
from financial_analyst.schemas.portfolio import (
    NonNegativeDecimal,
    PortfolioSnapshot,
    PricePoint,
)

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


class ScenarioRunRequest(BaseModel):
    """Read-only deterministic stress/what-if simulation request."""

    model_config = ConfigDict(extra="ignore")

    snapshot: PortfolioSnapshot
    shock: ScenarioShock | None = None
    include_defaults: bool = True


class ScenarioRunResponse(BaseModel):
    """Deterministic stress/what-if scenario results."""

    model_config = ConfigDict(extra="ignore")

    as_of: str | None = None
    results: list[ScenarioResult]


@dataclass(slots=True)
class AppServices:
    """In-memory service dependencies attached to ``app.state.services``."""

    settings: Settings
    llm_router: LLMRouter
    market_tool: MarketDataTool
    web_tool: WebResearchTool


def _scrub_ask_response(response: AskResponse, secrets: list[str]) -> AskResponse:
    """Scrub any known secrets from ``AskResponse`` fields before returning or printing."""
    if not secrets:
        return response
    brief = response.structured_brief
    if brief is not None:
        brief = brief.model_copy(
            update={
                "headline": scrub_secrets(brief.headline, *secrets),
                "executive_summary": scrub_secrets(brief.executive_summary, *secrets),
                "recommendations": [
                    rec.model_copy(
                        update={
                            "title": scrub_secrets(rec.title, *secrets),
                            "rationale": scrub_secrets(rec.rationale, *secrets),
                        }
                    )
                    for rec in brief.recommendations
                ],
                "risks": [scrub_secrets(item, *secrets) for item in brief.risks],
                "assumptions_and_gaps": [
                    scrub_secrets(item, *secrets) for item in brief.assumptions_and_gaps
                ],
            }
        )
    scrubbed_trace = [
        entry.model_copy(
            update={
                "summary": scrub_secrets(entry.summary, *secrets)
                if entry.summary is not None
                else None
            }
        )
        for entry in response.trace
    ]
    return response.model_copy(
        update={
            "answer": scrub_secrets(response.answer, *secrets),
            "structured_brief": brief,
            "model": scrub_secrets(response.model, *secrets),
            "trace": scrubbed_trace,
        }
    )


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
    market_tool: MarketDataTool | None = None,
) -> FullQuantAnalysis:
    """Run all deterministic quant engines and aggregate warnings and data gaps."""
    extra_series: dict[str, list[PricePoint]] = {}
    if market_tool is not None:
        for holding in snapshot.holdings:
            if (
                snapshot.price_history.get(holding.asset)
                or snapshot.price_history.get(holding.ticker)
                or holding.asset in extra_series
            ):
                continue
            symbol = resolve_yahoo_symbol(
                holding.ticker,
                holding.platform_code,
                holding.currency,
                holding.kind,
            )
            if symbol is not None:
                pts = market_tool.fetch_history(
                    symbol,
                    period="1y",
                    currency=holding.currency,
                    fx_rates=snapshot.fx,
                )
                if pts:
                    extra_series[holding.asset] = pts
        for bench_symbol in snapshot.performance.benchmarks:
            if snapshot.price_history.get(bench_symbol) or bench_symbol in extra_series:
                continue
            pts = market_tool.fetch_history(
                bench_symbol,
                period="1y",
                fx_rates=snapshot.fx,
            )
            if pts:
                extra_series[bench_symbol] = pts

    risk = analyze_risk(
        snapshot,
        extra_series=extra_series or None,
        risk_free_rate_pct=settings.risk_free_rate_pct,
    )
    movers_7d = compute_movers(snapshot, days=7)
    rebalance = build_rebalance_plan(snapshot, add_eur=add_eur)
    tax = analyze_tax_opportunities(snapshot)
    monte_carlo = simulate_goals(
        snapshot,
        annual_volatility=risk.annualized_volatility_pct,
        seed=42,
    )
    benchmarks = analyze_benchmarks(
        snapshot,
        extra_series=extra_series or None,
        risk_free_rate_pct=settings.risk_free_rate_pct,
    )
    scenarios = run_stress_suite(snapshot)
    screener = screen_underweight_candidates(snapshot, rebalance)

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
        benchmarks=benchmarks,
        scenarios=scenarios,
        screener=screener,
        warnings=warnings,
        data_gaps=data_gaps,
    )


def _raise_sanitized_llm_error(
    exc: Exception,
    settings: Settings,
    raw_api_key: str | None,
) -> None:
    if not isinstance(exc, (RuntimeError, TimeoutError, ConnectionError, OSError)):
        raise exc
    secrets = collect_known_secrets(settings, raw_api_key)
    safe_msg = scrub_secrets(str(exc), *secrets)
    logger.warning("LLM execution failed (%s): %s", type(exc).__name__, safe_msg)
    lower = safe_msg.lower()
    status_code = 503 if "no api key configured" in lower else 502
    raise HTTPException(
        status_code=status_code,
        detail=f"Upstream LLM request failed: {safe_msg}",
    ) from None


def execute_portfolio_audit(
    *,
    snapshot: PortfolioSnapshot,
    settings: Settings,
    llm_router: LLMRouter,
    market_tool: MarketDataTool | None = None,
    web_tool: WebResearchTool | None = None,
    add_eur: Decimal = Decimal("0.00"),
    api_key_override: str | None = None,
    provider_override: ProviderName | None = None,
) -> PortfolioAnalysisResponse:
    """Run deterministic quant engines plus full-committee LLM audit with secret scrubbing."""
    quant = build_full_quant_analysis(
        snapshot,
        settings,
        add_eur=add_eur,
        market_tool=market_tool,
    )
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
        llm_router=llm_router,
        market_tool=market_tool,
        web_tool=web_tool,
        settings=settings,
    )
    secrets = collect_known_secrets(settings, api_key_override)
    safe_response = _scrub_ask_response(response, secrets)
    brief = safe_response.structured_brief or build_advisory_brief(
        snapshot=snapshot,
        answer_text=safe_response.answer,
        quant_findings={"risk": quant.risk.model_dump(mode="json")},
        tax_rebalance_findings={
            "rebalance": quant.rebalance.model_dump(mode="json"),
            "tax": quant.tax.model_dump(mode="json"),
        },
        market_findings={},
    )
    return PortfolioAnalysisResponse(quant=quant, brief=brief, response=safe_response)


def _extract_llm_context(
    request: Request,
    x_llm_api_key: str | None,
    x_llm_provider: str | None,
) -> tuple[AppServices, ProviderName | None, str | None, list[str]]:
    """Validate and extract service dependencies, provider/key overrides, and secret list."""
    services = _get_services(request)
    api_key_override = _normalize_api_key(x_llm_api_key)
    provider_override = _parse_provider_header(x_llm_provider)
    _ensure_llm_configured(services.llm_router, provider_override, api_key_override)
    secrets = collect_known_secrets(services.settings, x_llm_api_key)
    return services, provider_override, api_key_override, secrets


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
        _validate_question(payload.question)
        services, provider_override, api_key_override, secrets = _extract_llm_context(
            request, x_llm_api_key, x_llm_provider
        )
        try:
            response = run_analysis(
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
            return _scrub_ask_response(response, secrets)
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
        _validate_question(payload.question)
        services, provider_override, api_key_override, secrets = _extract_llm_context(
            request, x_llm_api_key, x_llm_provider
        )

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
        services, provider_override, api_key_override, _ = _extract_llm_context(
            request, x_llm_api_key, x_llm_provider
        )

        if isinstance(payload, AnalyzePortfolioRequest):
            snapshot = payload.snapshot
            add_eur = payload.add_eur
        else:
            snapshot = payload
            add_eur = Decimal("0.00")

        try:
            return execute_portfolio_audit(
                snapshot=snapshot,
                settings=services.settings,
                llm_router=services.llm_router,
                market_tool=services.market_tool,
                web_tool=services.web_tool,
                add_eur=add_eur,
                api_key_override=api_key_override,
                provider_override=provider_override,
            )
        except HTTPException:
            raise
        except Exception as exc:
            _raise_sanitized_llm_error(exc, services.settings, x_llm_api_key)
            raise  # unreachable

    @router.post("/v1/scenarios/run", response_model=ScenarioRunResponse)
    def run_scenarios(payload: ScenarioRunRequest) -> ScenarioRunResponse:
        results: list[ScenarioResult] = []
        if payload.include_defaults:
            results.extend(run_stress_suite(payload.snapshot))
        if payload.shock is not None:
            results.append(run_stress_scenario(payload.snapshot, payload.shock))
        return ScenarioRunResponse(as_of=payload.snapshot.as_of, results=results)

    return router


__all__ = [
    "AnalyzePortfolioRequest",
    "AppServices",
    "HealthResponse",
    "PortfolioAnalysisResponse",
    "ScenarioRunRequest",
    "ScenarioRunResponse",
    "build_full_quant_analysis",
    "build_router",
    "collect_known_secrets",
    "execute_portfolio_audit",
    "scrub_secrets",
]