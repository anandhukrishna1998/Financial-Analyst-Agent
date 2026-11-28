"""Tests for deterministic quantitative risk, concentration, and 7-day movers engine."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from financial_analyst.quant import analyze_risk, compute_movers
from financial_analyst.schemas.analysis import MoverItem, RiskMetrics
from financial_analyst.schemas.portfolio import (
    OverviewSummary,
    PortfolioSnapshot,
    PricePoint,
)
from tests.fixtures.sangam_snapshot import build_demo_snapshot


def test_risk_metrics_computes_sharpe_sortino_drawdown_var_hhi_and_correlations() -> None:
    snap = build_demo_snapshot()
    metrics = analyze_risk(snap, risk_free_rate_pct=3.0)

    assert isinstance(metrics, RiskMetrics)
    assert metrics.as_of == snap.as_of
    assert metrics.observations == len(snap.net_worth_series)
    assert metrics.risk_free_rate_pct == 3.0

    assert metrics.annualized_return_pct is not None
    assert math.isfinite(metrics.annualized_return_pct)
    assert metrics.annualized_volatility_pct is not None
    assert metrics.annualized_volatility_pct > 0.0

    assert metrics.sharpe_ratio is not None
    assert math.isfinite(metrics.sharpe_ratio)
    assert metrics.sortino_ratio is not None
    assert math.isfinite(metrics.sortino_ratio)

    assert metrics.max_drawdown_pct is not None
    assert metrics.max_drawdown_pct <= 0.0
    assert metrics.calmar_ratio is not None
    assert math.isfinite(metrics.calmar_ratio)

    assert metrics.var_95_daily_pct is not None
    assert metrics.var_95_daily_pct <= 0.0
    assert metrics.cvar_95_daily_pct is not None
    assert metrics.cvar_95_daily_pct <= metrics.var_95_daily_pct

    assert 0.0 < metrics.hhi <= 1.0
    assert metrics.effective_holdings == pytest.approx(1.0 / metrics.hhi, rel=1e-4)
    assert metrics.top_holding_weight_pct == pytest.approx(40.0, rel=1e-3)
    assert metrics.top_3_weight_pct > metrics.top_holding_weight_pct
    assert metrics.top_5_weight_pct >= metrics.top_3_weight_pct

    assert metrics.diversification_ratio is not None
    assert metrics.diversification_ratio >= 1.0

    assert metrics.broker_concentration["IBKR"] == pytest.approx(46.6667, rel=1e-3)
    assert metrics.currency_concentration["EUR"] == pytest.approx(70.6667, rel=1e-3)
    assert metrics.sector_concentration["Information Technology"] == pytest.approx(24.5)

    assets = [h.asset for h in snap.holdings]
    assert set(metrics.correlation_matrix.keys()) == set(assets)
    for asset_a in assets:
        assert metrics.correlation_matrix[asset_a][asset_a] == pytest.approx(1.0, abs=1e-9)
        for asset_b in assets:
            corr_ab = metrics.correlation_matrix[asset_a][asset_b]
            corr_ba = metrics.correlation_matrix[asset_b][asset_a]
            assert math.isfinite(corr_ab)
            assert -1.0 <= corr_ab <= 1.0
            assert corr_ab == pytest.approx(corr_ba, abs=1e-9)

    assert metrics.insufficient_history_assets == []


def test_insufficient_price_history_handled_gracefully() -> None:
    snap = build_demo_snapshot()
    snap.price_history.pop("INF179K01XQ0", None)
    snap.net_worth_series = snap.net_worth_series[-1:]

    metrics = analyze_risk(snap)

    assert metrics.observations == 1
    assert metrics.annualized_return_pct is None
    assert metrics.annualized_volatility_pct is None
    assert metrics.sharpe_ratio is None
    assert metrics.sortino_ratio is None
    assert metrics.max_drawdown_pct is None
    assert metrics.calmar_ratio is None
    assert metrics.var_95_daily_pct is None
    assert metrics.cvar_95_daily_pct is None
    assert "INF179K01XQ0" in metrics.insufficient_history_assets
    assert any("insufficient_price_history" in note for note in metrics.notes)
    assert 0.0 < metrics.hhi <= 1.0
    assert math.isfinite(metrics.effective_holdings)


def test_zero_variance_series_handled_gracefully() -> None:
    snap = build_demo_snapshot()
    snap.net_worth_series = [
        PricePoint(date=p.date, value_eur=Decimal("45000.00"))
        for p in snap.net_worth_series
    ]
    snap.price_history["SGB"] = [
        PricePoint(date=p.date, value_eur=Decimal("66.00"))
        for p in snap.price_history["SGB"]
    ]

    metrics = analyze_risk(snap)

    assert metrics.observations == len(snap.net_worth_series)
    assert metrics.annualized_volatility_pct == 0.0
    assert metrics.sharpe_ratio is None
    assert metrics.sortino_ratio is None
    assert metrics.calmar_ratio is None
    assert "SGB" in metrics.insufficient_history_assets
    assert any("insufficient_price_history" in note for note in metrics.notes)


def test_compute_movers_returns_top_7d_gainers_and_losers() -> None:
    snap = build_demo_snapshot()
    movers = compute_movers(snap, days=7)

    assert len(movers) == len(snap.holdings)
    assert all(isinstance(m, MoverItem) for m in movers)
    assert all(m.days == 7 for m in movers)

    # Sorted descending by percentage change: gainers first, losers last.
    pct_changes = [m.change_pct for m in movers]
    assert pct_changes == sorted(pct_changes, reverse=True)
    assert movers[0].change_pct > 0.0
    assert movers[-1].change_pct < 0.0

    # Verify exact math from price_history for BTC and IS3N.
    holding_by_asset = {h.asset: h for h in snap.holdings}
    mover_by_asset = {m.asset: m for m in movers}

    for asset in ("BTC", "IS3N", "VWCE"):
        series = snap.price_history[asset]
        expected_start = series[-8].value_eur
        expected_end = series[-1].value_eur
        expected_pct = float((expected_end - expected_start) / expected_start * Decimal("100"))
        expected_eur = (
            (expected_end - expected_start) * holding_by_asset[asset].quantity
        ).quantize(Decimal("0.01"))

        item = mover_by_asset[asset]
        assert item.start_price_eur == expected_start
        assert item.end_price_eur == expected_end
        assert item.change_pct == pytest.approx(expected_pct, rel=1e-6)
        assert item.change_eur == expected_eur


def test_analyze_risk_merges_extra_series_and_handles_empty_snapshot() -> None:
    snap = build_demo_snapshot()
    removed = snap.price_history.pop("INF179K01XQ0")
    metrics = analyze_risk(snap, extra_series={"INF179K01XQ0": removed})

    assert "INF179K01XQ0" not in metrics.insufficient_history_assets
    assert "INF179K01XQ0" in metrics.correlation_matrix

    empty_snap = PortfolioSnapshot(
        as_of="2026-11-25T18:00:00Z",
        overview=OverviewSummary(total_eur=Decimal("0.00")),
    )
    empty_metrics = analyze_risk(empty_snap)
    assert empty_metrics.observations == 0
    assert empty_metrics.hhi == 0.0
    assert empty_metrics.effective_holdings == 0.0
    assert empty_metrics.sharpe_ratio is None
    assert any("insufficient_price_history" in note for note in empty_metrics.notes)
    assert compute_movers(empty_snap) == []


def test_ticker_fallback_does_not_duplicate_correlation_matrix_entries() -> None:
    snap = build_demo_snapshot()
    # Rename holding.asset while keeping price_history keyed by holding.ticker.
    for holding in snap.holdings:
        if holding.ticker == "VWCE":
            holding.asset = "VANGUARD_ALL_WORLD"
        elif holding.ticker == "IS3N":
            holding.asset = "ISHARES_EM"

    # Also ensure an insufficient ticker-keyed fallback is not duplicated in correlation_matrix.
    snap.price_history["IS3N"] = snap.price_history["IS3N"][-1:]

    metrics = analyze_risk(snap)

    expected_valid = {h.asset for h in snap.holdings if h.asset != "ISHARES_EM"}
    assert set(metrics.correlation_matrix.keys()) == expected_valid
    assert "VWCE" not in metrics.correlation_matrix
    assert "IS3N" not in metrics.correlation_matrix
    assert "ISHARES_EM" in metrics.insufficient_history_assets


def test_hhi_aggregates_duplicate_asset_rows_and_skips_non_positive_gaps() -> None:
    snap = build_demo_snapshot()
    # Split VWCE (18000 EUR, 40%) into two 9000 EUR rows with the same holding.asset.
    vwce = snap.holdings[0]
    part_a = vwce.model_copy(update={"value_eur": Decimal("9000.00"), "platform": "IBKR-1"})
    part_b = vwce.model_copy(update={"value_eur": Decimal("9000.00"), "platform": "IBKR-2"})
    snap.holdings = [part_a, part_b, *snap.holdings[1:]]

    baseline_metrics = analyze_risk(build_demo_snapshot())
    split_metrics = analyze_risk(snap)

    assert split_metrics.hhi == pytest.approx(baseline_metrics.hhi, rel=1e-9)
    assert split_metrics.top_holding_weight_pct == pytest.approx(40.0, rel=1e-6)

    # Non-positive gap in price_history must not bridge across the gap as a single return.
    snap_gap = build_demo_snapshot()
    snap_gap.price_history["VWCE"] = [
        PricePoint(date="2026-11-20", value_eur=Decimal("100.00")),
        PricePoint(date="2026-11-21", value_eur=Decimal("0.00")),
        PricePoint(date="2026-11-22", value_eur=Decimal("150.00")),
    ]
    gap_metrics = analyze_risk(snap_gap)
    assert "VWCE" in gap_metrics.insufficient_history_assets


