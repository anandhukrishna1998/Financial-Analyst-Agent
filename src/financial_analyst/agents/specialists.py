"""Supervisor routing and deterministic-first specialist agents."""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any, Literal

from financial_analyst.agents.state import AnalystState, IntentKind
from financial_analyst.config import Settings, get_settings
from financial_analyst.connectors import (
    MarketDataTool,
    WebResearchTool,
    resolve_yahoo_symbol,
    sanitize_untrusted_text,
)
from financial_analyst.quant import (
    analyze_risk,
    analyze_tax_opportunities,
    build_rebalance_plan,
    compute_movers,
    simulate_goals,
)
from financial_analyst.schemas.advisory import ToolTrace
from financial_analyst.schemas.portfolio import PortfolioSnapshot

_START_MARKER = "[UNTRUSTED_EXTERNAL_TEXT]"
_END_MARKER = "[/UNTRUSTED_EXTERNAL_TEXT]"


def _normalize_untrusted_snippet(raw_snippet: str, *, marked_untrusted: bool) -> str:
    """Ensure untrusted snippet is sanitized and cleanly framed without marker spoofing."""
    trimmed = raw_snippet.strip()
    if (
        marked_untrusted
        and trimmed.startswith(_START_MARKER)
        and trimmed.endswith(_END_MARKER)
    ):
        inner = trimmed[len(_START_MARKER) : -len(_END_MARKER)].strip()
        if _START_MARKER not in inner and _END_MARKER not in inner:
            return sanitize_untrusted_text(inner, wrap=True)
    return sanitize_untrusted_text(trimmed, wrap=True)


_SPECIALIST_MAP: dict[IntentKind, list[str]] = {
    "quick_qa": [],
    "portfolio_health": ["portfolio_quant"],
    "rebalance_tax": ["tax_rebalance"],
    "goal_fire": ["portfolio_quant", "tax_rebalance"],
    "asset_deep_dive": ["portfolio_quant", "market_macro"],
    "weekly_brief": ["portfolio_quant", "tax_rebalance", "market_macro"],
    "full_committee": ["portfolio_quant", "tax_rebalance", "market_macro"],
}


def classify_intent(question: str, mode: Literal["ask", "brief", "audit"]) -> IntentKind:
    """Classify user query and mode into an orchestration intent."""
    if mode == "brief":
        return "weekly_brief"
    if mode == "audit":
        return "full_committee"

    q = question.strip().lower()
    if any(
        phrase in q
        for phrase in (
            "analyze my portfolio",
            "suggest improvements",
            "full review",
            "committee",
            "comprehensive",
            "overall review",
            "everything",
        )
    ):
        return "full_committee"

    has_risk_kw = any(
        kw in q
        for kw in (
            "risk",
            "sharpe",
            "sortino",
            "volatility",
            "drawdown",
            "var",
            "cvar",
            "correlation",
            "concentration",
            "hhi",
            "overlap",
            "xray",
            "x-ray",
            "lookthrough",
            "diversif",
            "mover",
            "health",
        )
    )
    has_rebal_tax_kw = any(
        kw in q
        for kw in (
            "rebalance",
            "tax",
            "harvest",
            "ltcg",
            "stcg",
            "fifo",
            "drift",
            "target allocation",
            "sip",
        )
    )
    has_goal_kw = any(
        kw in q
        for kw in (
            "fire",
            "goal",
            "retire",
            "monte carlo",
            "down payment",
            "corpus",
            "projection",
            "on track",
        )
    )
    has_market_kw = any(
        kw in q
        for kw in (
            "news",
            "macro",
            "outlook",
            "market",
            "deep dive",
            "valuation",
            "p/e",
            "pe ratio",
            "fundamentals",
        )
    )

    matched_domains = sum([has_risk_kw, has_rebal_tax_kw, has_goal_kw, has_market_kw])
    if matched_domains >= 2:
        return "full_committee"
    if has_rebal_tax_kw:
        return "rebalance_tax"
    if has_goal_kw:
        return "goal_fire"
    if has_market_kw:
        return "asset_deep_dive"
    if has_risk_kw:
        return "portfolio_health"

    if any(
        phrase in q
        for phrase in (
            "net worth",
            "total portfolio",
            "total value",
            "how much",
            "cash",
            "list my holdings",
            "what do i hold",
            "what are my holdings",
            "breakdown",
            "platform",
        )
    ):
        return "quick_qa"

    return "full_committee"


def select_specialists(intent: IntentKind) -> list[str]:
    """Return specialist node names for an intent."""
    return list(_SPECIALIST_MAP.get(intent, ["portfolio_quant", "tax_rebalance", "market_macro"]))


def _extract_target_assets(question: str, snapshot: PortfolioSnapshot) -> list[str]:
    """Identify holding tickers explicitly mentioned in question, or top 3 holdings."""
    q_lower = question.lower()
    matched: list[str] = []
    for holding in snapshot.holdings:
        if (
            holding.asset.lower() in q_lower
            or holding.ticker.lower() in q_lower
            or holding.name.lower() in q_lower
        ):
            if holding.asset not in matched:
                matched.append(holding.asset)
    if matched:
        return matched[:3]
    ranked = sorted(snapshot.holdings, key=lambda h: (-h.value_eur, h.asset))
    return [h.asset for h in ranked[:3]]


def supervisor_node(state: AnalystState) -> dict[str, Any]:
    """Classify request intent and choose parallel specialist branches."""
    snapshot = state["snapshot"]
    question = state["question"]
    mode = state.get("mode", "ask")
    intent = classify_intent(question, mode)
    selected = select_specialists(intent)
    target_assets = _extract_target_assets(question, snapshot)
    return {
        "intent": intent,
        "selected_specialists": selected,
        "target_assets": target_assets,
    }


class PortfolioQuantAgent:
    """Specialist executing deterministic risk, movers, and look-through X-ray analysis."""

    name = "PortfolioQuantAgent"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def run(self, state: AnalystState) -> dict[str, Any]:
        snapshot = state["snapshot"]
        traces: list[ToolTrace] = []
        tools_called: list[str] = []

        t0 = time.perf_counter()
        risk = analyze_risk(snapshot, risk_free_rate_pct=self._settings.risk_free_rate_pct)
        movers = compute_movers(snapshot, days=7)
        quant_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tools_called.append("quant_risk")
        traces.append(
            ToolTrace(
                tool_id="quant_risk",
                agent=self.name,
                status="ok",
                duration_ms=quant_ms,
                summary=(
                    f"Computed risk (obs={risk.observations}, hhi={risk.hhi:.4f}) "
                    f"and {len(movers)} 7d movers."
                ),
            )
        )

        t1 = time.perf_counter()
        lt = snapshot.lookthrough
        overlap_summary = [
            {
                "fund_a": pair.fund_a,
                "fund_b": pair.fund_b,
                "overlap_pct": pair.overlap_pct,
                "shared_holdings": pair.shared_holdings,
            }
            for pair in lt.overlap_pairs
        ]
        xray_findings: dict[str, Any] = {
            "coverage_pct": lt.coverage_pct,
            "top_holdings": [h.model_dump(mode="json") for h in lt.top_holdings[:5]],
            "sectors": lt.sectors,
            "countries": lt.countries,
            "overlap_pairs": overlap_summary,
        }
        xray_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        tools_called.append("lookthrough_xray")
        traces.append(
            ToolTrace(
                tool_id="lookthrough_xray",
                agent=self.name,
                status="ok",
                duration_ms=xray_ms,
                summary=(
                    f"Look-through coverage {lt.coverage_pct:.1f}%, "
                    f"{len(lt.overlap_pairs)} overlap pair(s)."
                ),
            )
        )

        findings = {
            "risk": risk.model_dump(mode="json"),
            "movers_7d": [m.model_dump(mode="json") for m in movers],
            "lookthrough_xray": xray_findings,
        }
        note = (
            f"Quant: top holding {risk.top_holding_weight_pct:.2f}%, "
            f"HHI {risk.hhi:.4f}, 7d movers={len(movers)}, "
            f"lookthrough coverage={lt.coverage_pct:.1f}%."
        )
        return {
            "quant_findings": findings,
            "tools_called": tools_called,
            "trace": traces,
            "specialist_notes": [note],
        }


class TaxRebalanceAgent:
    """Specialist executing rebalancing, jurisdiction-isolated tax, and FIRE Monte Carlo."""

    name = "TaxRebalanceAgent"

    def run(self, state: AnalystState) -> dict[str, Any]:
        snapshot = state["snapshot"]
        add_eur = state.get("add_eur", Decimal("0.00"))
        traces: list[ToolTrace] = []
        tools_called: list[str] = []

        t0 = time.perf_counter()
        rebalance = build_rebalance_plan(snapshot, add_eur=add_eur)
        reb_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tools_called.append("rebalance_plan")
        traces.append(
            ToolTrace(
                tool_id="rebalance_plan",
                agent=self.name,
                status="ok",
                duration_ms=reb_ms,
                summary=(
                    f"targets_set={rebalance.targets_set}, "
                    f"max_drift={rebalance.max_drift_pct:.2f}%."
                ),
            )
        )

        t1 = time.perf_counter()
        tax = analyze_tax_opportunities(snapshot)
        tax_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        tools_called.append("tax_optimizer")
        traces.append(
            ToolTrace(
                tool_id="tax_optimizer",
                agent=self.name,
                status="ok",
                duration_ms=tax_ms,
                summary=(
                    f"India LTCG headroom INR {tax.india_fy.ltcg_remaining_headroom_inr}, "
                    f"EUR harvestable loss EUR {tax.eur_bucket.total_harvestable_loss_eur}."
                ),
            )
        )

        t2 = time.perf_counter()
        risk_for_vol = analyze_risk(snapshot)
        mc_results = simulate_goals(
            snapshot,
            annual_volatility=risk_for_vol.annualized_volatility_pct,
            seed=42,
        )
        mc_ms = round((time.perf_counter() - t2) * 1000.0, 2)
        tools_called.append("goals_monte_carlo")
        traces.append(
            ToolTrace(
                tool_id="goals_monte_carlo",
                agent=self.name,
                status="ok",
                duration_ms=mc_ms,
                summary=f"Simulated {len(mc_results)} goal(s).",
            )
        )

        findings = {
            "rebalance": rebalance.model_dump(mode="json"),
            "tax": tax.model_dump(mode="json"),
            "monte_carlo": [g.model_dump(mode="json") for g in mc_results],
        }
        note = (
            f"Tax/Rebalance: max drift {rebalance.max_drift_pct:.2f}%, "
            f"India LTCG headroom INR {tax.india_fy.ltcg_remaining_headroom_inr}, "
            f"goals={len(mc_results)}."
        )
        return {
            "tax_rebalance_findings": findings,
            "tools_called": tools_called,
            "trace": traces,
            "specialist_notes": [note],
        }


class MarketMacroAgent:
    """Specialist fetching live quotes and sanitized untrusted news for target assets."""

    name = "MarketMacroAgent"

    def __init__(
        self,
        market_tool: MarketDataTool | None = None,
        web_tool: WebResearchTool | None = None,
    ) -> None:
        self._market_tool = market_tool or MarketDataTool()
        self._web_tool = web_tool or WebResearchTool()

    def run(self, state: AnalystState) -> dict[str, Any]:
        snapshot = state["snapshot"]
        target_assets = state.get("target_assets") or []
        by_asset = {h.asset: h for h in snapshot.holdings}
        selected_holdings = [by_asset[a] for a in target_assets if a in by_asset]
        if not selected_holdings:
            selected_holdings = sorted(snapshot.holdings, key=lambda h: (-h.value_eur, h.asset))[:3]

        traces: list[ToolTrace] = []
        tools_called: list[str] = []

        t0 = time.perf_counter()
        quotes: list[dict[str, Any]] = []
        resolved_symbols: list[str] = []
        for holding in selected_holdings[:3]:
            symbol = resolve_yahoo_symbol(
                holding.ticker,
                holding.platform_code,
                holding.currency,
                holding.kind,
            )
            if symbol is None:
                quotes.append(
                    {
                        "asset": holding.asset,
                        "symbol": None,
                        "note": "unsupported_for_yahoo_lookup",
                    }
                )
                continue
            resolved_symbols.append(symbol)
            quote = self._market_tool.fetch_quote_and_fundamentals(symbol)
            history_points = self._market_tool.fetch_history(
                symbol,
                period="1mo",
                currency=holding.currency,
                fx_rates=snapshot.fx,
            )
            quotes.append(
                {
                    "asset": holding.asset,
                    "history_points_1m": len(history_points),
                    **quote,
                }
            )

        mkt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tools_called.append("market_data")
        traces.append(
            ToolTrace(
                tool_id="market_data",
                agent=self.name,
                status="ok",
                duration_ms=mkt_ms,
                summary=(
                    f"Inspected {len(quotes)} asset(s) "
                    f"({len(resolved_symbols)} Yahoo symbol(s))."
                ),
            )
        )

        t1 = time.perf_counter()
        news_items: list[dict[str, Any]] = []
        queries = [h.name for h in selected_holdings[:2]] or ["global equity ETF macro outlook"]
        for query in queries:
            raw_results = self._web_tool.search_news(query, max_results=2)
            for item in raw_results:
                raw_snippet = str(item.get("snippet") or "")
                snippet = _normalize_untrusted_snippet(
                    raw_snippet,
                    marked_untrusted=bool(item.get("untrusted")),
                )
                news_items.append(
                    {
                        "query": sanitize_untrusted_text(query, max_chars=200, wrap=True),
                        "title": sanitize_untrusted_text(
                            str(item.get("title") or ""),
                            wrap=True,
                        ),
                        "url": str(item.get("url") or ""),
                        "snippet": snippet,
                        "source": str(item.get("source") or ""),
                        "date": str(item.get("date") or ""),
                        "untrusted": True,
                    }
                )
        web_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        tools_called.append("web_research")
        traces.append(
            ToolTrace(
                tool_id="web_research",
                agent=self.name,
                status="ok",
                duration_ms=web_ms,
                summary=f"Retrieved {len(news_items)} untrusted-framed news snippet(s).",
            )
        )

        findings = {
            "quotes": quotes,
            "untrusted_news": news_items,
        }
        note = f"MarketMacro: {len(quotes)} quote(s), {len(news_items)} untrusted news snippet(s)."
        return {
            "market_findings": findings,
            "tools_called": tools_called,
            "trace": traces,
            "specialist_notes": [note],
        }


__all__ = [
    "MarketMacroAgent",
    "PortfolioQuantAgent",
    "TaxRebalanceAgent",
    "classify_intent",
    "select_specialists",
    "supervisor_node",
]
