"""Streamlit Portfolio Intelligence Workbench powered by ``financial_analyst``."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from financial_analyst.agents.critic import build_advisory_brief, convert_eur_to_display
from financial_analyst.agents.graph import run_analysis
from financial_analyst.config import ProviderName, Settings, collect_known_secrets, scrub_secrets
from financial_analyst.connectors import (
    build_demo_snapshot,
    fetch_snapshot_from_bridge,
    parse_snapshot_csv,
    parse_snapshot_payload,
)
from financial_analyst.llm.router import FakeLLM, LLMRouter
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
    BenchmarkReport,
    MonteCarloResult,
    MoverItem,
    RebalancePlan,
    RiskMetrics,
    ScenarioResult,
    ScenarioShock,
    ScreenerReport,
    TaxHarvestReport,
    TaxLotCandidate,
)
from financial_analyst.schemas.portfolio import PortfolioSnapshot

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True, slots=True)
class DashboardData:
    """Aggregated deterministic quant and advisory payload for workbench tabs."""

    snapshot: PortfolioSnapshot
    risk: RiskMetrics
    movers: list[MoverItem]
    rebalance: RebalancePlan
    tax: TaxHarvestReport
    monte_carlo: list[MonteCarloResult]
    benchmarks: BenchmarkReport
    scenarios: list[ScenarioResult]
    screener: ScreenerReport
    brief: AdvisoryBrief


def sanitize_chat_query(raw: str) -> str:
    """Strip ASCII control characters while preserving tickers, percentages, JSON, and CSV."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", normalized)
    return cleaned.strip()


def prepare_dashboard_data(
    snapshot: PortfolioSnapshot,
    add_eur: Decimal = Decimal("0"),
    risk_free_rate_pct: float = 3.0,
    seed: int | None = 42,
) -> DashboardData:
    """Compute all deterministic risk, mover, rebalance, tax, MC, and brief outputs."""
    if not add_eur.is_finite() or add_eur < Decimal("0"):
        raise ValueError("add_eur must be a finite non-negative Decimal")

    risk = analyze_risk(snapshot, risk_free_rate_pct=risk_free_rate_pct)
    movers = compute_movers(snapshot, days=7)
    rebalance = build_rebalance_plan(snapshot, add_eur=add_eur)
    tax = analyze_tax_opportunities(snapshot)
    monte_carlo = simulate_goals(
        snapshot,
        annual_volatility=risk.annualized_volatility_pct,
        seed=seed,
    )
    benchmarks = analyze_benchmarks(snapshot, risk_free_rate_pct=risk_free_rate_pct)
    scenarios = run_stress_suite(snapshot)
    screener = screen_underweight_candidates(snapshot, rebalance)
    brief = build_advisory_brief(
        snapshot=snapshot,
        answer_text="",
        quant_findings={
            "risk": risk.model_dump(mode="json"),
            "lookthrough_xray": {
                "overlap_pairs": [
                    p.model_dump(mode="json") for p in snapshot.lookthrough.overlap_pairs
                ]
            },
            "benchmarks": benchmarks.model_dump(mode="json"),
            "scenarios": [s.model_dump(mode="json") for s in scenarios],
        },
        tax_rebalance_findings={
            "rebalance": rebalance.model_dump(mode="json"),
            "tax": tax.model_dump(mode="json"),
            "screener": screener.model_dump(mode="json"),
        },
        market_findings={},
    )
    return DashboardData(
        snapshot=snapshot,
        risk=risk,
        movers=movers,
        rebalance=rebalance,
        tax=tax,
        monte_carlo=monte_carlo,
        benchmarks=benchmarks,
        scenarios=scenarios,
        screener=screener,
        brief=brief,
    )


def _validate_api_url(raw_url: str) -> str:
    """Validate optional ANALYST_API_URL (http/https only, no embedded credentials)."""
    cleaned = raw_url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("ANALYST_API_URL must be an http:// or https:// URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError("ANALYST_API_URL must not embed credentials")
    return cleaned


def _pair_qa_history(history: list[tuple[str, str]] | None) -> list[tuple[str, str]]:
    """Convert workbench role-message list [('user', q), ('assistant', a)] to Q&A pairs."""
    if not history:
        return []
    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None
    for first, second in history:
        if first in {"user", "assistant"}:
            if first == "user":
                pending_user = second
            elif first == "assistant" and pending_user is not None:
                pairs.append((pending_user, second))
                pending_user = None
        else:
            pairs.append((first, second))
    return pairs


def execute_workbench_chat(
    *,
    snapshot: PortfolioSnapshot,
    question: str,
    mode: Literal["ask", "brief", "audit"] = "ask",
    history: list[tuple[str, str]] | None = None,
    add_eur: Decimal = Decimal("0"),
    analyst_api_url: str | None = None,
    provider_override: ProviderName | None = None,
    api_key_override: str | None = None,
    fake_llm: FakeLLM | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> AskResponse:
    """Execute a multi-agent query against ``ANALYST_API_URL`` or local ``run_analysis``."""
    clean_question = sanitize_chat_query(question)
    if not clean_question:
        raise ValueError("Question must not be empty.")

    qa_history = _pair_qa_history(history)
    clean_key = (api_key_override or "").strip() or None
    raw_url = (analyst_api_url or "").strip()
    if raw_url:
        target_url = _validate_api_url(raw_url)
        payload = AskRequest(
            question=clean_question,
            mode=mode,
            history=qa_history,
            snapshot=snapshot,
            add_eur=add_eur,
        )
        headers: dict[str, str] = {"Accept": "application/json"}
        if provider_override is not None:
            headers["X-LLM-Provider"] = provider_override
        if clean_key is not None:
            headers["X-LLM-Api-Key"] = clean_key

        with httpx.Client(
            timeout=60.0,
            follow_redirects=False,
            transport=http_transport,
        ) as client:
            http_response = client.post(
                f"{target_url}/v1/ask",
                json=payload.model_dump(mode="json"),
                headers=headers,
            )
            http_response.raise_for_status()
            parsed = AskResponse.model_validate(http_response.json())
            secrets = collect_known_secrets(Settings(), clean_key)
            return parsed.model_copy(
                update={"answer": scrub_secrets(parsed.answer, *secrets)}
            )

    settings = Settings()
    router = LLMRouter(settings=settings, fake_llm=fake_llm)
    response = run_analysis(
        snapshot=snapshot,
        question=clean_question,
        mode=mode,
        history=qa_history,
        api_key_override=clean_key,
        provider_override=provider_override,
        add_eur=add_eur,
        llm_router=router,
        settings=settings,
    )
    secrets = collect_known_secrets(settings, clean_key)
    return response.model_copy(update={"answer": scrub_secrets(response.answer, *secrets)})


def _format_money(amount_eur: Decimal, snapshot: PortfolioSnapshot) -> str:
    converted, ccy = convert_eur_to_display(amount_eur, snapshot)
    return f"{converted:,.2f} {ccy}"


def _build_net_worth_figure(snapshot: PortfolioSnapshot) -> go.Figure:
    _, disp_ccy = convert_eur_to_display(snapshot.overview.total_eur, snapshot)
    rows = [
        {
            "date": pt.date,
            "value": float(convert_eur_to_display(pt.value_eur, snapshot)[0]),
        }
        for pt in snapshot.net_worth_series
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="Net Worth Trajectory (No History)")
        return fig
    fig = px.area(
        df,
        x="date",
        y="value",
        title=f"Net Worth Trajectory ({disp_ccy})",
        labels={"date": "Date", "value": f"Value ({disp_ccy})"},
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20})
    return fig


def _build_allocation_figure(snapshot: PortfolioSnapshot) -> go.Figure:
    _, disp_ccy = convert_eur_to_display(snapshot.overview.total_eur, snapshot)
    buckets = snapshot.overview.by_class or snapshot.overview.by_platform
    rows = [
        {
            "name": b.name,
            "value": float(convert_eur_to_display(b.value_eur, snapshot)[0]),
        }
        for b in buckets
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="Portfolio Allocation (Empty)")
        return fig
    fig = px.pie(
        df,
        names="name",
        values="value",
        hole=0.45,
        title=f"Portfolio Allocation by Asset Class ({disp_ccy})",
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20})
    return fig


def _build_correlation_heatmap(risk: RiskMetrics) -> go.Figure:
    assets = list(risk.correlation_matrix.keys())
    if not assets:
        fig = go.Figure()
        fig.update_layout(title="Asset Correlation Matrix (Insufficient History)")
        return fig
    z = [
        [risk.correlation_matrix.get(row_a, {}).get(col_b, 0.0) for col_b in assets]
        for row_a in assets
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=assets,
            y=assets,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
            reversescale=True,
            text=[[f"{val:.2f}" for val in row] for row in z],
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        title="Daily Return Correlation Matrix",
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
    )
    return fig


def _build_rebalance_bar_figure(snapshot: PortfolioSnapshot) -> go.Figure:
    buckets = snapshot.rebalance.buckets
    if not buckets:
        fig = go.Figure()
        fig.update_layout(title="Current vs Target Allocation (No Targets Set)")
        return fig
    rows: list[dict[str, Any]] = []
    for bucket in buckets:
        rows.append(
            {"asset_class": bucket.asset_class, "series": "Current (%)", "pct": bucket.current_pct}
        )
        rows.append(
            {"asset_class": bucket.asset_class, "series": "Target (%)", "pct": bucket.target_pct}
        )
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="asset_class",
        y="pct",
        color="series",
        barmode="group",
        title="Current vs Target Asset Class Weights (%)",
        labels={"asset_class": "Asset Class", "pct": "Weight (%)", "series": ""},
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20})
    return fig


def _build_monte_carlo_figure(
    results: list[MonteCarloResult],
    snapshot: PortfolioSnapshot,
) -> go.Figure:
    if not results:
        fig = go.Figure()
        fig.update_layout(title="Goal Projections (No Goals Configured)")
        return fig
    _, disp_ccy = convert_eur_to_display(snapshot.overview.total_eur, snapshot)
    rows: list[dict[str, Any]] = []
    for item in results:
        rows.append(
            {
                "goal": item.goal_name,
                "percentile": "P10 (Conservative)",
                "value": float(convert_eur_to_display(item.p10_eur, snapshot)[0]),
            }
        )
        rows.append(
            {
                "goal": item.goal_name,
                "percentile": "P50 (Median)",
                "value": float(convert_eur_to_display(item.p50_eur, snapshot)[0]),
            }
        )
        rows.append(
            {
                "goal": item.goal_name,
                "percentile": "P90 (Optimistic)",
                "value": float(convert_eur_to_display(item.p90_eur, snapshot)[0]),
            }
        )
        rows.append(
            {
                "goal": item.goal_name,
                "percentile": "Target",
                "value": float(convert_eur_to_display(item.target_eur, snapshot)[0]),
            }
        )
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="goal",
        y="value",
        color="percentile",
        barmode="group",
        title=f"Monte Carlo Terminal Wealth Percentiles vs Target ({disp_ccy})",
        labels={"goal": "Goal", "value": f"Value ({disp_ccy})", "percentile": ""},
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20})
    return fig


def _tax_candidates_df(candidates: list[TaxLotCandidate]) -> pd.DataFrame:
    if not candidates:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "Platform": c.platform,
                "Asset": c.asset,
                "Ticker": c.ticker,
                "Held Days": c.held_days,
                "Term": c.term,
                "Action": c.action,
                "Gain (EUR)": float(c.gain_eur),
                "Gain (Native)": float(c.gain_native) if c.gain_native is not None else None,
                "Currency": c.currency,
                "Days to LT": c.days_to_long_term,
                "Rationale": c.rationale,
            }
            for c in candidates
        ]
    )


def _render_executive_tab(data: DashboardData) -> None:
    snap = data.snapshot
    brief = data.brief
    st.subheader(brief.headline)
    st.caption(
        f"Snapshot as of `{snap.as_of or 'N/A'}` · "
        f"Display currency `{snap.display_currency}` · Read-only analytical workbench"
    )

    c1, c2, c3, c4 = st.columns(4)
    delta_str = (
        f"{snap.overview.today_change_pct:+.2f}%"
        if snap.overview.today_change_pct is not None
        else None
    )
    c1.metric(
        "Total Portfolio",
        _format_money(snap.overview.total_eur, snap),
        delta_str,
    )
    c2.metric("Unrealized Gain", _format_money(snap.overview.unrealized_gain_eur, snap))
    c3.metric(
        "Portfolio XIRR",
        f"{snap.performance.xirr_pct:.2f}%" if snap.performance.xirr_pct is not None else "N/A",
    )
    c4.metric(
        "Max Rebalance Drift",
        f"{data.rebalance.max_drift_pct:.2f}%",
    )

    st.markdown(f"**Executive Summary:** {brief.executive_summary}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(_build_net_worth_figure(snap), width="stretch")
    with col_right:
        st.plotly_chart(_build_allocation_figure(snap), width="stretch")

    st.markdown("### Committee Recommendations")
    rec_rows = [
        {
            "Priority": r.priority.upper(),
            "Category": r.category,
            "Title": r.title,
            "Rationale": r.rationale,
            "Est. Impact": _format_money(r.estimated_impact_eur, snap)
            if r.estimated_impact_eur is not None
            else "—",
        }
        for r in brief.recommendations
    ]
    if rec_rows:
        st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)
    else:
        st.caption("No committee recommendations available for this snapshot.")

    if data.movers:
        _, disp_ccy = convert_eur_to_display(snap.overview.total_eur, snap)
        st.markdown("### 7-Day Movers")
        mover_rows = [
            {
                "Asset": m.asset,
                "Platform": m.platform,
                "Change (%)": round(m.change_pct, 2),
                f"Change ({disp_ccy})": float(convert_eur_to_display(m.change_eur, snap)[0]),
                f"Start ({disp_ccy})": float(convert_eur_to_display(m.start_price_eur, snap)[0]),
                f"End ({disp_ccy})": float(convert_eur_to_display(m.end_price_eur, snap)[0]),
            }
            for m in data.movers
        ]
        st.dataframe(pd.DataFrame(mover_rows), width="stretch", hide_index=True)

    if brief.risks or brief.assumptions_and_gaps:
        st.markdown("### Risks & Data Gaps")
        for item in brief.risks:
            st.warning(item)
        for gap in brief.assumptions_and_gaps:
            st.info(gap)
    st.caption(brief.disclaimer)


def _render_risk_tab(data: DashboardData) -> None:
    risk = data.risk
    st.subheader("Portfolio Risk, Tail Exposure & Correlation")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Ann. Return",
        f"{risk.annualized_return_pct:.2f}%" if risk.annualized_return_pct is not None else "N/A",
    )
    m2.metric(
        "Ann. Volatility",
        (
            f"{risk.annualized_volatility_pct:.2f}%"
            if risk.annualized_volatility_pct is not None
            else "N/A"
        ),
    )
    m3.metric(
        "Sharpe Ratio",
        f"{risk.sharpe_ratio:.2f}" if risk.sharpe_ratio is not None else "N/A",
    )
    m4.metric(
        "Sortino Ratio",
        f"{risk.sortino_ratio:.2f}" if risk.sortino_ratio is not None else "N/A",
    )

    m5, m6, m7, m8 = st.columns(4)
    m5.metric(
        "Max Drawdown",
        f"{risk.max_drawdown_pct:.2f}%" if risk.max_drawdown_pct is not None else "N/A",
    )
    m6.metric(
        "Daily VaR (95%)",
        f"{risk.var_95_daily_pct:.2f}%" if risk.var_95_daily_pct is not None else "N/A",
    )
    m7.metric(
        "Daily CVaR (95%)",
        f"{risk.cvar_95_daily_pct:.2f}%" if risk.cvar_95_daily_pct is not None else "N/A",
    )
    m8.metric("Effective Holdings (1/HHI)", f"{risk.effective_holdings:.2f}")

    st.plotly_chart(_build_correlation_heatmap(risk), width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Broker Concentration (%)**")
        st.dataframe(
            pd.DataFrame(
                [{"Broker": k, "Weight (%)": v} for k, v in risk.broker_concentration.items()]
            ),
            width="stretch",
            hide_index=True,
        )
    with c2:
        st.markdown("**Currency Exposure (%)**")
        st.dataframe(
            pd.DataFrame(
                [{"Currency": k, "Weight (%)": v} for k, v in risk.currency_concentration.items()]
            ),
            width="stretch",
            hide_index=True,
        )
    with c3:
        st.markdown("**Look-through Sector Exposure (%)**")
        st.dataframe(
            pd.DataFrame(
                [{"Sector": k, "Weight (%)": v} for k, v in risk.sector_concentration.items()]
            ),
            width="stretch",
            hide_index=True,
        )

    if risk.insufficient_history_assets:
        st.info(
            "Insufficient price history for: " + ", ".join(risk.insufficient_history_assets)
        )

    if data.benchmarks.comparisons:
        st.markdown("### Benchmark Excess Returns")
        bench_rows: list[dict[str, Any]] = []
        for comp in data.benchmarks.comparisons:
            for horizon, excess in comp.excess_return_pct.items():
                bench_rows.append(
                    {
                        "Benchmark": comp.benchmark,
                        "Horizon": horizon,
                        "Portfolio TWR (%)": comp.period_returns_pct.get(horizon),
                        "Benchmark TWR (%)": comp.benchmark_returns_pct.get(horizon),
                        "Excess Return (%)": excess,
                        "Beta": comp.beta,
                    }
                )
        if bench_rows:
            st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

    st.markdown("### Stress Tests & Custom What-If Simulator")
    _, disp_ccy = convert_eur_to_display(data.snapshot.overview.total_eur, data.snapshot)
    if data.scenarios:
        scen_rows = [
            {
                "Scenario": s.scenario_name,
                f"Baseline ({disp_ccy})": float(
                    convert_eur_to_display(s.baseline_total_eur, data.snapshot)[0]
                ),
                f"Stressed ({disp_ccy})": float(
                    convert_eur_to_display(s.stressed_total_eur, data.snapshot)[0]
                ),
                f"Delta ({disp_ccy})": float(
                    convert_eur_to_display(s.delta_eur, data.snapshot)[0]
                ),
                "Delta (%)": s.delta_pct,
                "Stressed HHI": s.stressed_hhi,
                "Max Drift (%)": s.stressed_max_drift_pct,
            }
            for s in data.scenarios
        ]
        st.dataframe(pd.DataFrame(scen_rows), width="stretch", hide_index=True)

    with st.expander("Run Custom What-If Shock"):
        sc1, sc2, sc3 = st.columns(3)
        eq_shock = float(sc1.slider("Equity Shock (%)", -50.0, 50.0, -15.0, 5.0))
        cr_shock = float(sc2.slider("Crypto Shock (%)", -80.0, 80.0, -30.0, 5.0))
        inr_shock = float(sc3.slider("INR FX Shock (%)", -30.0, 30.0, -5.0, 1.0))
        custom_res = run_stress_scenario(
            data.snapshot,
            ScenarioShock(
                name="Interactive What-If",
                equity_shock_pct=eq_shock,
                crypto_shock_pct=cr_shock,
                fx_shocks_pct={"INR": inr_shock},
            ),
        )
        r1, r2, r3 = st.columns(3)
        r1.metric(
            "Stressed Total",
            _format_money(custom_res.stressed_total_eur, data.snapshot),
            f"{custom_res.delta_pct:+.2f}%",
        )
        r2.metric("Stressed HHI", f"{custom_res.stressed_hhi:.4f}")
        r3.metric("Stressed Max Drift", f"{custom_res.stressed_max_drift_pct:.2f}%")


def _render_rebalance_tax_tab(data: DashboardData) -> None:
    rebal = data.rebalance
    tax = data.tax

    st.subheader("Rebalance Planner & Jurisdiction-Isolated Tax Optimization")
    st.plotly_chart(_build_rebalance_bar_figure(data.snapshot), width="stretch")

    add_disp, disp_ccy = convert_eur_to_display(rebal.add_eur, data.snapshot)
    col_cash, col_full = st.columns(2)
    with col_cash:
        st.markdown(f"#### Zero-Sell New Cash Allocation ({add_disp:.2f} {disp_ccy})")
        if rebal.new_cash_allocations:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Asset Class": a.asset_class,
                            f"Buy ({disp_ccy})": float(
                                convert_eur_to_display(a.amount_eur, data.snapshot)[0]
                            ),
                            "Candidates": ", ".join(a.candidate_assets),
                        }
                        for a in rebal.new_cash_allocations
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption(
                "Enter a positive New Cash (EUR) amount in the sidebar to compute zero-sell buys."
            )

    with col_full:
        st.markdown("#### Full Rebalance Schedule")
        if rebal.full_rebalance_trades:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Class": t.asset_class,
                            "Action": t.action.upper(),
                            "Current (%)": t.current_pct,
                            "Target (%)": t.target_pct,
                            f"Amount ({disp_ccy})": float(
                                convert_eur_to_display(t.amount_eur, data.snapshot)[0]
                            ),
                            "Tax Note": t.tax_note or "",
                        }
                        for t in rebal.full_rebalance_trades
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("Portfolio is aligned or no target weights are set.")

    st.divider()
    col_in, col_eur = st.columns(2)
    with col_in:
        india = tax.india_fy
        st.markdown(f"#### India FY {india.fy_label} (INR Isolated)")
        st.metric(
            "Remaining ₹1.25L LTCG Headroom",
            f"INR {india.ltcg_remaining_headroom_inr:,.2f}",
            f"Harvestable: INR {india.estimated_harvestable_ltcg_inr:,.2f}",
        )
        gain_df = _tax_candidates_df(india.gain_harvest_candidates)
        if not gain_df.empty:
            st.markdown("**LTCG Gain-Harvest Candidates**")
            st.dataframe(gain_df, width="stretch", hide_index=True)
        watch_in_df = _tax_candidates_df(india.near_long_term_watch)
        if not watch_in_df.empty:
            st.markdown("**45-Day ST → LT Watch (India)**")
            st.dataframe(watch_in_df, width="stretch", hide_index=True)

    with col_eur:
        eur = tax.eur_bucket
        st.markdown("#### EUR Bucket (IBKR / Binance Isolated)")
        st.metric(
            "Harvestable EUR Unrealized Losses",
            f"{eur.total_harvestable_loss_eur:,.2f} EUR",
        )
        loss_df = _tax_candidates_df(eur.loss_harvest_candidates)
        if not loss_df.empty:
            st.markdown("**EUR Tax-Loss Harvest Candidates**")
            st.dataframe(loss_df, width="stretch", hide_index=True)
        watch_eur_df = _tax_candidates_df(eur.near_long_term_watch)
        if not watch_eur_df.empty:
            st.markdown("**45-Day ST → LT Watch (EUR)**")
            st.dataframe(watch_eur_df, width="stretch", hide_index=True)

    for warn in tax.warnings:
        st.warning(warn)

    if data.screener.candidates:
        st.divider()
        st.markdown("#### Underweight Asset Class ETF Screener")
        scr_rows = [
            {
                "Symbol": c.symbol,
                "Name": c.name,
                "Class": c.asset_class,
                "Market": c.domicile_market,
                "Currency": c.currency,
                "TER (%)": c.ter_pct,
                "Distribution": c.distribution,
                "Role": c.role_summary,
            }
            for c in data.screener.candidates
        ]
        st.dataframe(pd.DataFrame(scr_rows), width="stretch", hide_index=True)


def _render_monte_carlo_tab(data: DashboardData) -> None:
    st.subheader("FIRE & Financial Goal Monte Carlo Projections")
    if not data.monte_carlo:
        st.info("No financial goals configured in this snapshot.")
        return

    _, disp_ccy = convert_eur_to_display(data.snapshot.overview.total_eur, data.snapshot)
    st.plotly_chart(
        _build_monte_carlo_figure(data.monte_carlo, data.snapshot),
        width="stretch",
    )
    rows = [
        {
            "Goal": mc.goal_name,
            "Kind": mc.goal_kind,
            f"Target ({disp_ccy})": float(
                convert_eur_to_display(mc.target_eur, data.snapshot)[0]
            ),
            f"Current ({disp_ccy})": float(
                convert_eur_to_display(mc.current_eur, data.snapshot)[0]
            ),
            "Horizon (mo)": mc.horizon_months,
            "Success (%)": mc.success_probability_pct,
            f"P10 ({disp_ccy})": float(convert_eur_to_display(mc.p10_eur, data.snapshot)[0]),
            f"P50 ({disp_ccy})": float(convert_eur_to_display(mc.p50_eur, data.snapshot)[0]),
            f"P90 ({disp_ccy})": float(convert_eur_to_display(mc.p90_eur, data.snapshot)[0]),
            f"80%-Conf Monthly ({disp_ccy})": float(
                convert_eur_to_display(
                    mc.required_monthly_contribution_80pct, data.snapshot
                )[0]
            ),
        }
        for mc in data.monte_carlo
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_chat_tab(
    snapshot: PortfolioSnapshot,
    add_eur: Decimal,
    analyst_api_url: str,
    provider_choice: str,
    api_key_input: str,
) -> None:
    st.subheader("Multi-Agent Investment Committee Chat")
    mode = cast(
        Literal["ask", "brief", "audit"],
        st.selectbox("Orchestration Mode", ["ask", "brief", "audit"], index=0),
    )

    if "workbench_chat_history" not in st.session_state:
        st.session_state["workbench_chat_history"] = []

    history: list[tuple[str, str]] = list(st.session_state["workbench_chat_history"])
    for role, content in history:
        with st.chat_message(role):
            st.markdown(content)

    raw_prompt = st.chat_input(
        "Ask about BRK.B, VaR, India ₹1.25L LTCG headroom, or portfolio rebalancing..."
    )
    if not raw_prompt:
        return

    clean_prompt = sanitize_chat_query(raw_prompt)
    if not clean_prompt:
        st.warning("Query cannot be empty.")
        return

    with st.chat_message("user"):
        st.markdown(clean_prompt)

    provider_override: ProviderName | None = (
        None if provider_choice == "auto" else cast(ProviderName, provider_choice)
    )
    fake_llm = FakeLLM() if provider_override == "fake" else None

    with st.chat_message("assistant"):
        with st.spinner("Running multi-agent committee..."):
            try:
                response = execute_workbench_chat(
                    snapshot=snapshot,
                    question=clean_prompt,
                    mode=mode,
                    history=history,
                    add_eur=add_eur,
                    analyst_api_url=analyst_api_url,
                    provider_override=provider_override,
                    api_key_override=api_key_input,
                    fake_llm=fake_llm,
                )
            except Exception as exc:
                safe_err = scrub_secrets(str(exc), api_key_input)
                st.error(f"Analysis failed: {safe_err}")
                return

        safe_answer = scrub_secrets(response.answer, api_key_input)
        st.markdown(safe_answer)
        meta_parts = [
            f"status={response.status}",
            f"model={response.model or 'n/a'}",
            f"tokens={response.input_tokens}/{response.output_tokens}",
        ]
        if response.tools_called:
            meta_parts.append(f"tools={', '.join(response.tools_called)}")
        st.caption(" · ".join(meta_parts))

    history.append(("user", clean_prompt))
    history.append(("assistant", safe_answer))
    st.session_state["workbench_chat_history"] = history[-20:]


@st.cache_data(ttl=30, show_spinner=False)
def _cached_fetch_bridge_snapshot(bridge_url: str) -> dict[str, Any]:
    """Fetch and cache the Sangam bridge JSON payload for 30s across widget reruns."""
    return fetch_snapshot_from_bridge(bridge_url).model_dump(mode="json")


def _load_sidebar_snapshot() -> PortfolioSnapshot:
    st.sidebar.header("Portfolio Snapshot")
    source_mode = st.sidebar.radio(
        "Snapshot Source",
        ["Demo Snapshot (EUR 45,000)", "Upload Sangam JSON/CSV", "Live Sangam Bridge"],
        index=0,
    )

    if source_mode == "Upload Sangam JSON/CSV":
        uploaded = st.sidebar.file_uploader(
            "Upload Sangam Snapshot JSON or CSV",
            type=["json", "csv"],
        )
        if uploaded is not None:
            try:
                raw_text = uploaded.getvalue().decode("utf-8")
                if uploaded.name.lower().endswith(".csv"):
                    return parse_snapshot_csv(raw_text)
                raw_payload = json.loads(raw_text)
                if not isinstance(raw_payload, dict):
                    raise ValueError("Uploaded JSON must be an object.")
                return parse_snapshot_payload(raw_payload)
            except Exception as exc:
                st.sidebar.error(f"Invalid snapshot file: {exc}")
        return build_demo_snapshot()

    if source_mode == "Live Sangam Bridge":
        bridge_url = st.sidebar.text_input(
            "Sangam Bridge URL",
            value=os.getenv("SANGAM_BRIDGE_URL", "http://127.0.0.1:8000"),
        )
        if bridge_url.strip():
            try:
                cached_json = _cached_fetch_bridge_snapshot(bridge_url.strip())
                return PortfolioSnapshot.model_validate(cached_json)
            except Exception as exc:
                st.sidebar.warning(f"Bridge unreachable ({exc}); using demo snapshot.")
        return build_demo_snapshot()

    return build_demo_snapshot()


def main() -> None:
    """Render the Streamlit Portfolio Intelligence Workbench."""
    st.set_page_config(
        page_title="Sangam Portfolio Intelligence Workbench",
        layout="wide",
    )
    st.title("Sangam Portfolio Intelligence Workbench")

    snapshot = _load_sidebar_snapshot()

    st.sidebar.header("Quantitative Controls")
    add_eur_raw = st.sidebar.number_input(
        "New Cash to Deploy (EUR)",
        min_value=0.0,
        value=0.0,
        step=100.0,
    )
    try:
        add_eur = Decimal(str(add_eur_raw)).quantize(Decimal("0.01"))
    except InvalidOperation:
        add_eur = Decimal("0.00")

    rf_rate = float(
        st.sidebar.number_input(
            "Risk-Free Rate (%)",
            min_value=0.0,
            max_value=20.0,
            value=3.0,
            step=0.25,
        )
    )

    st.sidebar.header("Multi-Agent Runtime")
    analyst_api_url = st.sidebar.text_input(
        "ANALYST_API_URL (optional)",
        value=os.getenv("ANALYST_API_URL", ""),
        help="Leave blank to run LangGraph locally; set e.g. http://127.0.0.1:8001 for API mode.",
    )
    provider_choice = st.sidebar.selectbox(
        "LLM Provider",
        ["auto", "google", "groq", "openai", "fake"],
        index=0,
    )
    api_key_input = st.sidebar.text_input(
        "Ephemeral LLM API Key (in-memory only)",
        type="password",
        help="Never persisted to disk or session state.",
    )

    dashboard_data = prepare_dashboard_data(
        snapshot=snapshot,
        add_eur=add_eur,
        risk_free_rate_pct=rf_rate,
        seed=42,
    )

    tabs = st.tabs(
        [
            "Executive Brief",
            "Risk & Correlation",
            "Rebalance & Tax Harvest",
            "FIRE Monte Carlo",
            "Multi-Agent Chat",
        ]
    )

    with tabs[0]:
        _render_executive_tab(dashboard_data)
    with tabs[1]:
        _render_risk_tab(dashboard_data)
    with tabs[2]:
        _render_rebalance_tax_tab(dashboard_data)
    with tabs[3]:
        _render_monte_carlo_tab(dashboard_data)
    with tabs[4]:
        _render_chat_tab(
            snapshot=snapshot,
            add_eur=add_eur,
            analyst_api_url=analyst_api_url,
            provider_choice=provider_choice,
            api_key_input=api_key_input,
        )


if __name__ == "__main__":
    main()


__all__ = [
    "DashboardData",
    "execute_workbench_chat",
    "main",
    "prepare_dashboard_data",
    "sanitize_chat_query",
]
