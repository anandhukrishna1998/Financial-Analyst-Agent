"""Tests for rebalance planner, jurisdiction-aware tax optimizer, and Monte Carlo FIRE engine."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from financial_analyst.quant import (
    analyze_tax_opportunities,
    build_rebalance_plan,
    simulate_goals,
)
from financial_analyst.schemas.analysis import (
    MonteCarloResult,
    RebalancePlan,
    TaxHarvestReport,
)
from financial_analyst.schemas.portfolio import OpenLot, RebalanceBucket
from tests.fixtures.sangam_snapshot import build_demo_snapshot


def test_rebalance_new_cash_and_full_schedule_sum_exact() -> None:
    snap = build_demo_snapshot()

    # Odd cash amount to exercise ROUND_DOWN + remainder allocation to largest share.
    add_eur = Decimal("1000.33")
    plan = build_rebalance_plan(snap, add_eur=add_eur)

    assert isinstance(plan, RebalancePlan)
    assert plan.targets_set is True
    assert plan.total_portfolio_eur == Decimal("45000.00")
    assert plan.add_eur == add_eur
    assert plan.max_drift_pct == pytest.approx(15.0, abs=1e-6)

    # New-cash allocations sum to add_eur to the exact cent and target underweight classes only.
    assert sum(item.amount_eur for item in plan.new_cash_allocations) == add_eur
    allocated_classes = {item.asset_class for item in plan.new_cash_allocations}
    assert allocated_classes == {"debt", "gold"}
    gold_alloc = next(a for a in plan.new_cash_allocations if a.asset_class == "gold")
    assert "SGB" in gold_alloc.candidate_assets

    # Full rebalance schedule must sum net-zero across buys and sells.
    buys = sum(t.amount_eur for t in plan.full_rebalance_trades if t.action == "buy")
    sells = sum(t.amount_eur for t in plan.full_rebalance_trades if t.action == "sell")
    assert buys > Decimal("0.00")
    assert buys == sells

    # Zero new cash emits no new_cash_allocations but still returns full rebalance trades.
    zero_cash_plan = build_rebalance_plan(snap, add_eur=Decimal("0"))
    assert zero_cash_plan.new_cash_allocations == []
    assert len(zero_cash_plan.full_rebalance_trades) == 4

    # Three-way split of 100.00 EUR across equal underweight buckets must still sum exactly.
    even_snap = build_demo_snapshot()
    even_snap.rebalance.buckets = [
        RebalanceBucket(
            asset_class="equity",
            current_eur=Decimal("0.00"),
            current_pct=0.0,
            target_pct=33.33,
            gap_pct=-33.33,
            shortfall_eur=Decimal("15000.00"),
        ),
        RebalanceBucket(
            asset_class="debt",
            current_eur=Decimal("0.00"),
            current_pct=0.0,
            target_pct=33.33,
            gap_pct=-33.33,
            shortfall_eur=Decimal("15000.00"),
        ),
        RebalanceBucket(
            asset_class="gold",
            current_eur=Decimal("0.00"),
            current_pct=0.0,
            target_pct=33.34,
            gap_pct=-33.34,
            shortfall_eur=Decimal("15000.00"),
        ),
    ]
    split_plan = build_rebalance_plan(even_snap, add_eur=Decimal("100.00"))
    assert sum(item.amount_eur for item in split_plan.new_cash_allocations) == Decimal("100.00")

    # targets_set=False handled cleanly.
    no_targets = build_demo_snapshot()
    no_targets.rebalance.targets_set = False
    empty_plan = build_rebalance_plan(no_targets, add_eur=Decimal("500.00"))
    assert empty_plan.targets_set is False
    assert empty_plan.new_cash_allocations == []
    assert empty_plan.full_rebalance_trades == []
    assert len(empty_plan.notes) >= 1


def test_tax_optimizer_separates_india_fy_and_eur_buckets_and_flags_45d_watch() -> None:
    snap = build_demo_snapshot()
    # Add an India FY loss lot to verify it stays in india_fy and never cross-offsets EUR bucket.
    snap.open_lots.append(
        OpenLot(
            platform="upstox",
            asset="TCS",
            ticker="TCS",
            name="Tata Consultancy Services",
            kind="stock",
            opened="2026-08-01",
            held_days=116,
            quantity=Decimal("10"),
            cost_eur=Decimal("500.00"),
            current_value_eur=Decimal("250.00"),
            unrealized_gain_eur=Decimal("-250.00"),
            cost_native=Decimal("45454.55"),
            current_value_native=Decimal("22727.27"),
            unrealized_gain_native=Decimal("-22727.28"),
            currency="INR",
        )
    )

    report = analyze_tax_opportunities(snap, min_loss_eur=Decimal("100"))
    assert isinstance(report, TaxHarvestReport)
    assert report.as_of == snap.as_of
    assert report.excluded_unreconciled_assets == []

    # India FY LTCG gain harvesting must stay inside remaining ₹85,000 headroom (of ₹1,25,000).
    india = report.india_fy
    assert india.ltcg_exemption_inr == Decimal("125000.00")
    assert india.ltcg_remaining_headroom_inr == Decimal("85000.00")
    assert len(india.gain_harvest_candidates) >= 1
    assert all(c.platform == "upstox" for c in india.gain_harvest_candidates)
    assert all(c.term == "long_term" for c in india.gain_harvest_candidates)
    total_harvest_inr = sum(
        (c.gain_native or Decimal("0")) for c in india.gain_harvest_candidates
    )
    assert Decimal("0") < total_harvest_inr <= india.ltcg_remaining_headroom_inr
    assert india.estimated_harvestable_ltcg_inr == total_harvest_inr

    # India FY loss lot stays in india_fy.loss_harvest_candidates only.
    assert [c.asset for c in india.loss_harvest_candidates] == ["TCS"]

    # Profitable lot with held_days == 340 appears in near_long_term_watch.
    watch_assets = {c.asset: c for c in india.near_long_term_watch}
    assert "RELIANCE" in watch_assets
    reliance_watch = watch_assets["RELIANCE"]
    assert reliance_watch.action == "hold_for_long_term"
    assert reliance_watch.term == "short_term"
    assert reliance_watch.days_to_long_term is not None
    assert 0 < reliance_watch.days_to_long_term <= 45

    # EUR bucket must contain only IBKR/Binance EUR lots; TCS India loss must NOT appear here.
    eur = report.eur_bucket
    assert [c.asset for c in eur.loss_harvest_candidates] == ["IS3N"]
    assert eur.total_harvestable_loss_eur == Decimal("450.00")

    # Zero / negative headroom emits 0 gain-harvest trades.
    zero_headroom_snap = build_demo_snapshot()
    zero_headroom_snap.tax.india_fy.ltcg_remaining_headroom_inr = Decimal("0.00")
    zero_report = analyze_tax_opportunities(zero_headroom_snap)
    assert zero_report.india_fy.gain_harvest_candidates == []
    assert zero_report.india_fy.estimated_harvestable_ltcg_inr == Decimal("0.00")

    neg_headroom_snap = build_demo_snapshot()
    neg_headroom_snap.tax.india_fy.ltcg_remaining_headroom_inr = Decimal("-15000.00")
    neg_report = analyze_tax_opportunities(neg_headroom_snap)
    assert neg_report.india_fy.gain_harvest_candidates == []
    assert neg_report.india_fy.estimated_harvestable_ltcg_inr == Decimal("0.00")


def test_tax_optimizer_ignores_unreconciled_holdings() -> None:
    snap = build_demo_snapshot()
    for holding in snap.holdings:
        if holding.asset in ("IS3N", "INF179K01XQ0"):
            holding.reconciliation_status = "mismatch"

    report = analyze_tax_opportunities(snap, min_loss_eur=Decimal("100"))

    assert set(report.excluded_unreconciled_assets) == {"IS3N", "INF179K01XQ0"}
    assert any("unreconciled" in w.lower() for w in report.warnings)

    all_flagged_assets = {
        c.asset
        for c in (
            report.india_fy.gain_harvest_candidates
            + report.india_fy.loss_harvest_candidates
            + report.india_fy.near_long_term_watch
            + report.eur_bucket.loss_harvest_candidates
            + report.eur_bucket.near_long_term_watch
        )
    }
    assert "IS3N" not in all_flagged_assets
    assert "INF179K01XQ0" not in all_flagged_assets
    assert report.eur_bucket.total_harvestable_loss_eur == Decimal("0.00")


def test_monte_carlo_seeded_reproducibility_and_contribution_solver() -> None:
    snap = build_demo_snapshot()

    res_a = simulate_goals(snap, annual_volatility=15.0, paths=1000, seed=42)
    res_b = simulate_goals(snap, annual_volatility=15.0, paths=1000, seed=42)

    assert len(res_a) == len(snap.goals) == 2
    assert all(isinstance(r, MonteCarloResult) for r in res_a)

    for a, b in zip(res_a, res_b, strict=True):
        assert a.goal_name == b.goal_name
        assert a.p10_eur == b.p10_eur
        assert a.p50_eur == b.p50_eur
        assert a.p90_eur == b.p90_eur
        assert a.success_probability_pct == b.success_probability_pct
        assert a.required_monthly_contribution_80pct == b.required_monthly_contribution_80pct
        assert a.median_reach_months == b.median_reach_months

        assert 0.0 <= a.success_probability_pct <= 100.0
        assert a.p10_eur <= a.p50_eur <= a.p90_eur
        assert math.isfinite(a.annual_volatility_pct)

    # Make first goal under-funded so solver must compute a higher contribution for >= 80%.
    underfunded = build_demo_snapshot()
    underfunded.goals[0].monthly_contribution_eur = Decimal("200.00")
    underfunded_res = simulate_goals(underfunded, annual_volatility=15.0, paths=1000, seed=123)
    fire_res = underfunded_res[0]
    assert fire_res.success_probability_pct < 80.0
    assert fire_res.required_monthly_contribution_80pct > Decimal("200.00")

    # Re-simulating with required_monthly_contribution_80pct and the same seed must achieve >= 80%.
    underfunded.goals[0].monthly_contribution_eur = fire_res.required_monthly_contribution_80pct
    verified_res = simulate_goals(underfunded, annual_volatility=15.0, paths=1000, seed=123)
    assert verified_res[0].success_probability_pct >= 80.0

    # Default annual_volatility=None uses portfolio realized volatility without error.
    auto_vol_res = simulate_goals(snap, annual_volatility=None, paths=500, seed=7)
    assert len(auto_vol_res) == 2
    assert all(r.annual_volatility_pct > 0.0 for r in auto_vol_res)


def test_tax_optimizer_excludes_breakeven_and_inr_gain_under_fx_depreciation() -> None:
    snap = build_demo_snapshot()
    # Break-even EUR lot and break-even INR lot must not be flagged even with min_loss_eur=0.
    snap.open_lots.extend(
        [
            OpenLot(
                platform="ibkr",
                asset="BREAKEVEN_EUR",
                ticker="BEUR",
                name="Break Even EUR",
                kind="etf",
                opened="2026-06-01",
                held_days=177,
                quantity=Decimal("10"),
                cost_eur=Decimal("1000.00"),
                current_value_eur=Decimal("1000.00"),
                unrealized_gain_eur=Decimal("0.00"),
                cost_native=Decimal("1000.00"),
                current_value_native=Decimal("1000.00"),
                unrealized_gain_native=Decimal("0.00"),
                currency="EUR",
            ),
            # INR gain (+50,000 INR) with negative EUR translation (-200 EUR) due to FX drop.
            OpenLot(
                platform="upstox",
                asset="FX_DRAG_INR",
                ticker="FXDRAG",
                name="INR Gain FX Loss",
                kind="stock",
                opened="2026-05-01",
                held_days=208,
                quantity=Decimal("100"),
                cost_eur=Decimal("2200.00"),
                current_value_eur=Decimal("2000.00"),
                unrealized_gain_eur=Decimal("-200.00"),
                cost_native=Decimal("150000.00"),
                current_value_native=Decimal("200000.00"),
                unrealized_gain_native=Decimal("50000.00"),
                currency="INR",
            ),
        ]
    )

    report = analyze_tax_opportunities(snap, min_loss_eur=Decimal("0"))
    india_loss_assets = {c.asset for c in report.india_fy.loss_harvest_candidates}
    eur_loss_assets = {c.asset for c in report.eur_bucket.loss_harvest_candidates}

    assert "BREAKEVEN_EUR" not in eur_loss_assets
    assert "FX_DRAG_INR" not in india_loss_assets
    assert "FX_DRAG_INR" not in eur_loss_assets


def test_monte_carlo_extreme_target_short_horizon_terminates_cleanly() -> None:
    snap = build_demo_snapshot()
    snap.goals = [snap.goals[0]]
    snap.goals[0].target_eur = Decimal("5000000000.00")
    snap.goals[0].target_date = "2026-12-25"  # 1-month horizon requiring > 2e9/month

    results = simulate_goals(snap, annual_volatility=15.0, paths=200, seed=99)
    assert len(results) == 1
    res = results[0]
    assert res.horizon_months == 1
    assert res.required_monthly_contribution_80pct > Decimal("0.00")

    snap.goals[0].monthly_contribution_eur = res.required_monthly_contribution_80pct
    verified = simulate_goals(snap, annual_volatility=15.0, paths=200, seed=99)
    assert verified[0].success_probability_pct >= 80.0


def test_rebalance_sell_tax_note_ignores_unreconciled_and_incomplete_cost_holdings() -> None:
    snap = build_demo_snapshot()
    # Mark both crypto holdings (overweight class -> sell trade) as incomplete/unreconciled.
    for holding in snap.holdings:
        if holding.asset == "BTC":
            holding.reconciliation_status = "mismatch"
        elif holding.asset == "ETH":
            holding.cost_status = "missing"

    plan = build_rebalance_plan(snap)
    crypto_sell = next(
        t for t in plan.full_rebalance_trades if t.asset_class == "crypto" and t.action == "sell"
    )
    assert crypto_sell.tax_note is not None
    assert "Check holding periods" not in crypto_sell.tax_note
    assert "incomplete" in crypto_sell.tax_note.lower()

    # In equity class, mark positive-gain holdings incomplete so only IS3N (-450 loss) is valid.
    snap2 = build_demo_snapshot()
    for holding in snap2.holdings:
        if holding.asset_class == "equity" and (holding.gain_eur or Decimal("0")) > Decimal("0"):
            holding.cost_status = "missing"

    plan2 = build_rebalance_plan(snap2)
    eq_sell = next(
        t for t in plan2.full_rebalance_trades if t.asset_class == "equity" and t.action == "sell"
    )
    assert eq_sell.tax_note is not None
    # Must not claim both gains and losses exist when all gain holdings have incomplete cost_status.
    assert "Prefer tax-loss or LTCG-headroom lots" not in eq_sell.tax_note
    assert "incomplete" in eq_sell.tax_note.lower()


def test_tax_optimizer_ignores_missing_cost_status_holdings() -> None:
    snap = build_demo_snapshot()
    for holding in snap.holdings:
        if holding.asset == "IS3N":
            holding.cost_status = "missing"
        elif holding.asset == "INF179K01XQ0":
            holding.cost_status = "partial"

    report = analyze_tax_opportunities(snap, min_loss_eur=Decimal("100"))
    assert set(report.excluded_unreconciled_assets) == {"IS3N", "INF179K01XQ0"}
    assert report.eur_bucket.total_harvestable_loss_eur == Decimal("0.00")
    flagged = {
        c.asset
        for c in (
            report.india_fy.gain_harvest_candidates
            + report.india_fy.loss_harvest_candidates
            + report.india_fy.near_long_term_watch
            + report.eur_bucket.loss_harvest_candidates
            + report.eur_bucket.near_long_term_watch
        )
    }
    assert "IS3N" not in flagged
    assert "INF179K01XQ0" not in flagged


def test_tax_optimizer_skips_upstox_lot_when_native_gain_and_fx_missing() -> None:
    snap = build_demo_snapshot()
    snap.fx.pop("INR", None)
    for lot in snap.open_lots:
        if lot.platform.lower() == "upstox":
            lot.unrealized_gain_native = None

    # Also add an Upstox loss lot with missing native gain & missing INR FX.
    snap.open_lots.append(
        OpenLot(
            platform="upstox",
            asset="TCS",
            ticker="TCS",
            name="Tata Consultancy Services",
            kind="stock",
            opened="2026-08-01",
            held_days=116,
            quantity=Decimal("10"),
            cost_eur=Decimal("500.00"),
            current_value_eur=Decimal("250.00"),
            unrealized_gain_eur=Decimal("-250.00"),
            unrealized_gain_native=None,
            currency="INR",
        )
    )

    report = analyze_tax_opportunities(snap, min_loss_eur=Decimal("100"))
    assert report.india_fy.gain_harvest_candidates == []
    assert report.india_fy.loss_harvest_candidates == []
    assert report.india_fy.near_long_term_watch == []
    assert report.india_fy.estimated_harvestable_ltcg_inr == Decimal("0.00")
    assert any("fx" in n.lower() or "inr" in n.lower() for n in report.india_fy.notes)
    assert any("fx" in w.lower() or "inr" in w.lower() for w in report.warnings)

    # Case-insensitive FX lookup works when snapshot.fx uses lowercase key and lot has whitespace.
    case_snap = build_demo_snapshot()
    inr_rate = case_snap.fx.pop("INR")
    case_snap.fx = {"inr": inr_rate}
    for lot in case_snap.open_lots:
        if lot.platform.lower() == "upstox":
            lot.unrealized_gain_native = None
            lot.currency = " inr "

    case_report = analyze_tax_opportunities(case_snap, min_loss_eur=Decimal("100"))
    assert len(case_report.india_fy.gain_harvest_candidates) >= 1
    assert case_report.india_fy.estimated_harvestable_ltcg_inr > Decimal("1000.00")


def test_rebalance_quantizes_fractional_buckets_and_mc_skips_risk_when_no_goals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap = build_demo_snapshot()
    snap.rebalance.buckets[0].current_eur = Decimal("30900.004")
    snap.rebalance.buckets[1].current_eur = Decimal("0.004")
    snap.rebalance.buckets[2].current_eur = Decimal("3300.004")
    snap.rebalance.buckets[3].current_eur = Decimal("10799.988")

    plan = build_rebalance_plan(snap)
    buys = sum(t.amount_eur for t in plan.full_rebalance_trades if t.action == "buy")
    sells = sum(t.amount_eur for t in plan.full_rebalance_trades if t.action == "sell")
    assert buys == sells

    from financial_analyst.quant import monte_carlo

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("analyze_risk should not run when snapshot.goals is empty")

    monkeypatch.setattr(monte_carlo, "analyze_risk", _boom)
    no_goal_snap = build_demo_snapshot()
    no_goal_snap.goals = []
    assert simulate_goals(no_goal_snap) == []


def test_tax_eur_pct_threshold_india_fx_decoupling_and_mc_10_20_30y_fallback() -> None:
    """Test -5% EUR threshold, INR gain sign independence, and 10/20/30y MC horizons."""
    snap = build_demo_snapshot()
    # Small EUR lot losing -6% (-60 EUR < 100 EUR min) should still qualify via -5% threshold.
    snap.open_lots.append(
        OpenLot(
            platform="ibkr",
            asset="SMALL_LOSS",
            ticker="SML",
            name="Small Loss ETF",
            kind="etf",
            opened="2026-08-01",
            held_days=116,
            quantity=Decimal("10"),
            cost_eur=Decimal("1000.00"),
            current_value_eur=Decimal("940.00"),
            unrealized_gain_eur=Decimal("-60.00"),
            cost_native=Decimal("1000.00"),
            current_value_native=Decimal("940.00"),
            unrealized_gain_native=Decimal("-60.00"),
            currency="EUR",
        )
    )
    # India LT lot with +30,000 INR gain despite -150 EUR FX translation drop stays India-eligible.
    snap.open_lots.append(
        OpenLot(
            platform="upstox",
            asset="FX_DRAG_LT",
            ticker="FXDLT",
            name="India FX Drag LT",
            kind="stock",
            opened="2025-01-10",
            held_days=684,
            quantity=Decimal("50"),
            cost_eur=Decimal("1500.00"),
            current_value_eur=Decimal("1350.00"),
            unrealized_gain_eur=Decimal("-150.00"),
            cost_native=Decimal("110000.00"),
            current_value_native=Decimal("190000.00"),
            unrealized_gain_native=Decimal("80000.00"),
            currency="INR",
        )
    )

    report = analyze_tax_opportunities(snap, min_loss_eur=Decimal("100"), min_loss_pct=5.0)
    assert "SMALL_LOSS" in {c.asset for c in report.eur_bucket.loss_harvest_candidates}
    assert "FX_DRAG_LT" in {c.asset for c in report.india_fy.gain_harvest_candidates}

    # Goal without target_date should simulate 10y, 20y, and 30y horizons.
    multi_snap = build_demo_snapshot()
    multi_snap.goals = [multi_snap.goals[0].model_copy(update={"target_date": None})]
    mc_multi = simulate_goals(multi_snap, annual_volatility=15.0, paths=300, seed=42)
    assert [res.horizon_months for res in mc_multi] == [120, 240, 360]



