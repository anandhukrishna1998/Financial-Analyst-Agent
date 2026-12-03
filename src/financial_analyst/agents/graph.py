"""LangGraph StateGraph compilation and sync/async execution entry points."""

from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from financial_analyst.agents.critic import CriticSynthesizerAgent
from financial_analyst.agents.specialists import (
    BullBearThesisAgent,
    MarketMacroAgent,
    PortfolioQuantAgent,
    TaxRebalanceAgent,
    supervisor_node,
)
from financial_analyst.agents.state import AnalystState
from financial_analyst.config import ProviderName, Settings, get_settings
from financial_analyst.connectors import MarketDataTool, WebResearchTool
from financial_analyst.llm.router import LLMRouter
from financial_analyst.schemas.advisory import AskResponse
from financial_analyst.schemas.portfolio import PortfolioSnapshot


def _route_from_supervisor(state: AnalystState) -> list[Send]:
    """Fan out to 1-3 specialist branches or jump straight to critic_synthesizer."""
    selected = state.get("selected_specialists") or []
    if not selected:
        return [Send("critic_synthesizer", state)]
    return [Send(node_name, state) for node_name in selected]


def _route_after_critic(state: AnalystState) -> str:
    """Loop back to critic_synthesizer at most max_revisions times."""
    if state.get("needs_revision"):
        return "critic_synthesizer"
    return END


def build_analyst_graph(
    *,
    llm_router: LLMRouter | None = None,
    market_tool: MarketDataTool | None = None,
    web_tool: WebResearchTool | None = None,
    settings: Settings | None = None,
) -> Any:
    """Compile the Sangam multi-agent LangGraph StateGraph."""
    active_settings = settings or (
        llm_router.settings if llm_router is not None else get_settings()
    )
    router = llm_router or LLMRouter(settings=active_settings)

    quant_agent = PortfolioQuantAgent(settings=active_settings, market_tool=market_tool)
    tax_rebal_agent = TaxRebalanceAgent()
    market_agent = MarketMacroAgent(market_tool=market_tool, web_tool=web_tool)
    bull_bear_agent = BullBearThesisAgent(llm_router=router, settings=active_settings)
    critic_agent = CriticSynthesizerAgent(llm_router=router, settings=active_settings)

    graph = StateGraph(AnalystState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("portfolio_quant", quant_agent.run)
    graph.add_node("tax_rebalance", tax_rebal_agent.run)
    graph.add_node("market_macro", market_agent.run)
    graph.add_node("bull_bear_thesis", bull_bear_agent.run)
    graph.add_node("critic_synthesizer", critic_agent.run)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        ["portfolio_quant", "tax_rebalance", "market_macro", "critic_synthesizer"],
    )
    graph.add_edge("portfolio_quant", "bull_bear_thesis")
    graph.add_edge("tax_rebalance", "bull_bear_thesis")
    graph.add_edge("market_macro", "bull_bear_thesis")
    graph.add_edge("bull_bear_thesis", "critic_synthesizer")
    graph.add_conditional_edges(
        "critic_synthesizer",
        _route_after_critic,
        {"critic_synthesizer": "critic_synthesizer", END: END},
    )
    return graph.compile()


def _build_initial_state(
    *,
    snapshot: PortfolioSnapshot,
    question: str,
    mode: Literal["ask", "brief", "audit"],
    history: list[tuple[str, str]] | None,
    add_eur: Decimal,
    api_key_override: str | None,
    provider_override: ProviderName | None,
    max_revisions: int,
) -> AnalystState:
    return {
        "snapshot": snapshot,
        "question": question,
        "mode": mode,
        "history": list(history or []),
        "add_eur": add_eur,
        "api_key_override": api_key_override,
        "provider_override": provider_override,
        "tools_called": [],
        "trace": [],
        "specialist_notes": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "models_used": [],
        "revisions": 0,
        "max_revisions": max_revisions,
        "needs_revision": False,
    }


def _prepare_execution(
    *,
    snapshot: PortfolioSnapshot,
    question: str,
    mode: Literal["ask", "brief", "audit"],
    history: list[tuple[str, str]] | None,
    add_eur: Decimal,
    api_key_override: str | None,
    provider_override: ProviderName | None,
    llm_router: LLMRouter | None,
    market_tool: MarketDataTool | None,
    web_tool: WebResearchTool | None,
    settings: Settings | None,
) -> tuple[Any, AnalystState]:
    active_settings = settings or (
        llm_router.settings if llm_router is not None else get_settings()
    )
    compiled = build_analyst_graph(
        llm_router=llm_router,
        market_tool=market_tool,
        web_tool=web_tool,
        settings=active_settings,
    )
    initial_state = _build_initial_state(
        snapshot=snapshot,
        question=question,
        mode=mode,
        history=history,
        add_eur=add_eur,
        api_key_override=api_key_override,
        provider_override=provider_override,
        max_revisions=active_settings.max_revisions,
    )
    return compiled, initial_state


def run_analysis(
    snapshot: PortfolioSnapshot,
    question: str,
    mode: Literal["ask", "brief", "audit"] = "ask",
    history: list[tuple[str, str]] | None = None,
    api_key_override: str | None = None,
    provider_override: ProviderName | None = None,
    *,
    add_eur: Decimal = Decimal("0.00"),
    llm_router: LLMRouter | None = None,
    market_tool: MarketDataTool | None = None,
    web_tool: WebResearchTool | None = None,
    settings: Settings | None = None,
) -> AskResponse:
    """Execute the multi-agent portfolio analysis synchronously and return ``AskResponse``."""
    compiled, initial_state = _prepare_execution(
        snapshot=snapshot,
        question=question,
        mode=mode,
        history=history,
        add_eur=add_eur,
        api_key_override=api_key_override,
        provider_override=provider_override,
        llm_router=llm_router,
        market_tool=market_tool,
        web_tool=web_tool,
        settings=settings,
    )
    result = compiled.invoke(initial_state)
    final_response = result.get("final_response")
    if isinstance(final_response, AskResponse):
        return final_response
    return AskResponse(
        answer=str(result.get("draft_answer") or ""),
        structured_brief=result.get("draft_brief"),
        tools_called=list(result.get("tools_called") or []),
        model=(result.get("models_used") or [""])[-1],
        input_tokens=int(result.get("input_tokens") or 0),
        output_tokens=int(result.get("output_tokens") or 0),
        status="error",
        trace=list(result.get("trace") or []),
    )


async def stream_analysis(
    snapshot: PortfolioSnapshot,
    question: str,
    mode: Literal["ask", "brief", "audit"] = "ask",
    history: list[tuple[str, str]] | None = None,
    api_key_override: str | None = None,
    provider_override: ProviderName | None = None,
    *,
    add_eur: Decimal = Decimal("0.00"),
    llm_router: LLMRouter | None = None,
    market_tool: MarketDataTool | None = None,
    web_tool: WebResearchTool | None = None,
    settings: Settings | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stream node-level progress events followed by the final ``AskResponse`` payload."""
    compiled, initial_state = _prepare_execution(
        snapshot=snapshot,
        question=question,
        mode=mode,
        history=history,
        add_eur=add_eur,
        api_key_override=api_key_override,
        provider_override=provider_override,
        llm_router=llm_router,
        market_tool=market_tool,
        web_tool=web_tool,
        settings=settings,
    )

    final_response: AskResponse | None = None
    async for chunk in compiled.astream(initial_state, stream_mode="updates"):
        if not isinstance(chunk, dict):
            continue
        for node_name, delta in chunk.items():
            if not isinstance(delta, dict):
                continue
            event_payload: dict[str, Any] = {
                "event": "node_update",
                "node": node_name,
            }
            if "intent" in delta:
                event_payload["intent"] = delta["intent"]
            if "selected_specialists" in delta:
                event_payload["selected_specialists"] = delta["selected_specialists"]
            if "tools_called" in delta:
                event_payload["tools_called"] = delta["tools_called"]
            if "needs_revision" in delta:
                event_payload["needs_revision"] = delta["needs_revision"]
            yield event_payload

            maybe_final = delta.get("final_response")
            if isinstance(maybe_final, AskResponse):
                final_response = maybe_final

    if final_response is None:
        final_response = AskResponse(
            answer="Analysis completed without a final response payload.",
            status="error",
        )
    yield {
        "event": "final",
        "response": final_response.model_dump(mode="json"),
    }


__all__ = ["build_analyst_graph", "run_analysis", "stream_analysis"]
