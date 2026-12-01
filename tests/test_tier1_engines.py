"""Tests for Tier 1 quant engines: scenarios, benchmarks, and underweight ETF screener."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import pytest

from financial_analyst.connectors import MarketDataTool, build_demo_snapshot
from financial_analyst.quant import (
    analyze_benchmarks,
    build_rebalance_plan,
    parse_what_if_question,
    run_stress_scenario,
    run_stress_suite,
    screen_underweight_candidates,
)
from financial_analyst.schemas.analysis import ScenarioShock
from financial_analyst.schemas.portfolio import PricePoint


def test_stress_scenarios_equity_crash_inr_drop_and_reallocation() -> None:
    snap = build_demo_snapshot()
    suite = run_stress_suite(snap)
    assert len(suite) == 4

    eq_crash = next(s for s in suite if "Equity Crash" in s.scenario_name)
    assert eq_crash.baseline_total_eur == Decimal("45000.00")
    assert eq_crash.stressed_total_eur < eq_crash.baseline_total_eur
    assert eq_crash.delta_eur < Decimal("0.00")
    # Equity 30900 * -20% = -6180; Crypto 10800 * -25% = -2700; Gold 3300 * +5% = +165 => -8715
    assert eq_crash.delta_eur == Decimal("-8715.00")

    inr_drop = next(s for s in suite if "INR" in s.scenario_name)
    # INR holdings = 13200 EUR -> -10% = -1320.00 EUR
    assert inr_drop.delta_eur == Decimal("-1320.00")

    # Reallocate 50% of BTC (3500 EUR) into debt -> reduces HHI and max drift, emits tax note.
    realloc = run_stress_scenario(
        snap,
        ScenarioShock(
            name="Trim Crypto",
            reallocate_from="BTC",
            reallocate_to="debt",
            reallocate_pct=50.0,
        ),
    )
    assert realloc.stressed_total_eur == realloc.baseline_total_eur
    assert realloc.delta_eur == Decimal("0.00")
    assert realloc.stressed_hhi < realloc.baseline_hhi
    assert realloc.stressed_max_drift_pct < realloc.baseline_max_drift_pct
    assert realloc.realized_tax_note is not None
    assert "EUR bucket" in realloc.realized_tax_note


def test_parse_what_if_question_handles_reallocation_and_market_shocks() -> None:
    snap = build_demo_snapshot()

    shift = parse_what_if_question("What if I sell 50% of BTC into debt?", snap)
    assert shift is not None
    assert shift.reallocate_from == "BTC"
    assert shift.reallocate_to == "debt"
    assert shift.reallocate_pct == 50.0

    crash = parse_what_if_question("What if equities drop 20% and INR falls 10%?", snap)
    assert crash is not None
    assert crash.equity_shock_pct == -20.0
    assert crash.fx_shocks_pct["INR"] == -10.0

    assert parse_what_if_question("What is my net worth?", snap) is None


def test_benchmark_engine_computes_twr_excess_and_daily_factor_metrics() -> None:
    snap = build_demo_snapshot()
    basic_report = analyze_benchmarks(snap)
    assert len(basic_report.comparisons) == 2

    urth = next(c for c in basic_report.comparisons if c.benchmark == "URTH")
    # Portfolio 1m=3.4 vs URTH 1m=2.4 -> +1.0; ytd=14.6 vs 12.1 -> +2.5
    assert urth.excess_return_pct["1m"] == pytest.approx(1.0, abs=1e-6)
    assert urth.excess_return_pct["ytd"] == pytest.approx(2.5, abs=1e-6)
    assert urth.beta is None

    # Provide synthetic URTH daily series aligned with net_worth_series dates.
    start = date.fromisoformat(snap.net_worth_series[0].date)
    urth_series: list[PricePoint] = []
    val = Decimal("100.00")
    for idx in range(len(snap.net_worth_series)):
        dt = (start + timedelta(days=idx)).isoformat()
        if idx > 0:
            step = Decimal("0.005") if idx % 2 == 0 else Decimal("-0.003")
            val = (val * (Decimal("1") + step)).quantize(Decimal("0.01"))
        urth_series.append(PricePoint(date=dt, value_eur=val))

    factor_report = analyze_benchmarks(snap, extra_series={"URTH": urth_series})
    urth_full = next(c for c in factor_report.comparisons if c.benchmark == "URTH")
    assert urth_full.beta is not None
    assert urth_full.tracking_error_pct is not None
    assert urth_full.upside_capture_pct is not None
    assert urth_full.downside_capture_pct is not None


def test_underweight_screener_finds_debt_and_gold_candidates_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap = build_demo_snapshot()
    plan = build_rebalance_plan(snap, add_eur=Decimal("1000.00"))

    report = screen_underweight_candidates(snap, plan)
    assert "debt" in report.underweight_classes
    assert "gold" in report.underweight_classes
    symbols = {c.symbol for c in report.candidates}
    assert "AGGH.DE" in symbols
    assert "XEON.DE" in symbols
    assert "SGLD.L" in symbols
    assert any("0 existing holdings" in n for n in report.notes)

    class _StubMarket(MarketDataTool):
        def fetch_quote_and_fundamentals(self, symbol: str) -> dict[str, Any]:
            return {"symbol": symbol, "price": 5.12, "day_change_pct": 0.05, "source": "stub"}

    enriched = screen_underweight_candidates(
        snap,
        plan,
        market_tool=_StubMarket(),
        enrich_quotes=True,
    )
    assert all(c.live_price == 5.12 for c in enriched.candidates)
