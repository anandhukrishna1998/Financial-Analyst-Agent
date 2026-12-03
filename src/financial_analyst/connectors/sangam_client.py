"""Read-only Sangam portfolio snapshot loader, HTTP bridge client, and demo fixture."""

from __future__ import annotations

import csv
import io
import json
import math
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from financial_analyst.schemas.portfolio import (
    AlertItem,
    AllocationBucket,
    CalendarTaxSummary,
    FxRate,
    GoalItem,
    Holding,
    IncomeAssetItem,
    IncomeSummary,
    IndiaFyTaxSummary,
    LookthroughHolding,
    LookthroughSummary,
    OpenLot,
    OverlapPair,
    OverviewSummary,
    PerformanceSummary,
    PlatformPerformance,
    PortfolioSnapshot,
    PricePoint,
    RebalanceBucket,
    RebalanceSummary,
    SipItem,
    TaxReportSummary,
    TransactionItem,
)

_MAX_RECENT_TRANSACTIONS = 100


def _generate_series(
    end_date: date,
    days: int,
    end_value: Decimal,
    daily_returns: list[Decimal],
) -> list[PricePoint]:
    """Generate a deterministic daily EUR series ending at ``end_value``."""
    values: list[Decimal] = [end_value]
    for idx in range(days - 1):
        ret = daily_returns[idx % len(daily_returns)]
        prev = (values[-1] / (Decimal("1") + ret)).quantize(Decimal("0.01"))
        values.append(prev)
    values.reverse()
    start_date = end_date - timedelta(days=days - 1)
    return [
        PricePoint(
            date=(start_date + timedelta(days=i)).isoformat(),
            value_eur=val,
        )
        for i, val in enumerate(values)
    ]


def build_demo_snapshot() -> PortfolioSnapshot:
    """Build a canonical EUR multi-broker Sangam snapshot totaling EUR 45,000.00."""
    as_of_date = date(2026, 11, 25)
    as_of_iso = "2026-11-25T18:00:00Z"

    holdings = [
        Holding(
            asset="VWCE",
            ticker="VWCE",
            name="Vanguard FTSE All-World UCITS ETF",
            kind="etf",
            platform="IBKR",
            platform_code="ibkr",
            asset_class="equity",
            quantity=Decimal("150"),
            currency="EUR",
            price_native=Decimal("120.00"),
            price_eur=Decimal("120.00"),
            value_eur=Decimal("18000.00"),
            cost_eur=Decimal("16500.00"),
            cost_status="ok",
            gain_eur=Decimal("1500.00"),
            gain_pct=9.09,
            gain_price_eur=Decimal("1500.00"),
            gain_fx_eur=Decimal("0.00"),
            reconciliation_status="ok",
            weight_pct=40.0,
            isin="IE00BK5BQT80",
        ),
        Holding(
            asset="IS3N",
            ticker="IS3N",
            name="iShares Core MSCI EM IMI UCITS ETF",
            kind="etf",
            platform="IBKR",
            platform_code="ibkr",
            asset_class="equity",
            quantity=Decimal("100"),
            currency="EUR",
            price_native=Decimal("30.00"),
            price_eur=Decimal("30.00"),
            value_eur=Decimal("3000.00"),
            cost_eur=Decimal("3450.00"),
            cost_status="ok",
            gain_eur=Decimal("-450.00"),
            gain_pct=-13.04,
            gain_price_eur=Decimal("-450.00"),
            gain_fx_eur=Decimal("0.00"),
            reconciliation_status="ok",
            weight_pct=6.67,
            isin="IE00BKM4GZ66",
        ),
        Holding(
            asset="RELIANCE",
            ticker="RELIANCE",
            name="Reliance Industries Ltd",
            kind="stock",
            platform="Upstox",
            platform_code="upstox",
            asset_class="equity",
            quantity=Decimal("200"),
            currency="INR",
            price_native=Decimal("2500.00"),
            price_eur=Decimal("27.50"),
            value_eur=Decimal("5500.00"),
            cost_eur=Decimal("4600.00"),
            cost_status="ok",
            gain_eur=Decimal("900.00"),
            gain_pct=19.57,
            gain_price_eur=Decimal("1020.00"),
            gain_fx_eur=Decimal("-120.00"),
            reconciliation_status="ok",
            weight_pct=12.22,
            isin="INE002A01018",
        ),
        Holding(
            asset="INF179K01XQ0",
            ticker="INF179K01XQ0",
            name="HDFC Flexi Cap Direct Growth",
            kind="mf",
            platform="Upstox",
            platform_code="upstox",
            asset_class="equity",
            quantity=Decimal("250"),
            currency="INR",
            price_native=Decimal("1600.00"),
            price_eur=Decimal("17.60"),
            value_eur=Decimal("4400.00"),
            cost_eur=Decimal("3600.00"),
            cost_status="ok",
            gain_eur=Decimal("800.00"),
            gain_pct=22.22,
            gain_price_eur=Decimal("890.00"),
            gain_fx_eur=Decimal("-90.00"),
            reconciliation_status="ok",
            weight_pct=9.78,
            isin="INF179K01XQ0",
        ),
        Holding(
            asset="SGB",
            ticker="SGB",
            name="Sovereign Gold Bond 2028",
            kind="gold",
            platform="Upstox",
            platform_code="upstox",
            asset_class="gold",
            quantity=Decimal("50"),
            currency="INR",
            price_native=Decimal("6000.00"),
            price_eur=Decimal("66.00"),
            value_eur=Decimal("3300.00"),
            cost_eur=Decimal("2700.00"),
            cost_status="ok",
            gain_eur=Decimal("600.00"),
            gain_pct=22.22,
            gain_price_eur=Decimal("680.00"),
            gain_fx_eur=Decimal("-80.00"),
            reconciliation_status="ok",
            weight_pct=7.33,
        ),
        Holding(
            asset="BTC",
            ticker="BTC",
            name="Bitcoin",
            kind="crypto",
            platform="Binance",
            platform_code="binance",
            asset_class="crypto",
            quantity=Decimal("0.08"),
            currency="EUR",
            price_native=Decimal("87500.00"),
            price_eur=Decimal("87500.00"),
            value_eur=Decimal("7000.00"),
            cost_eur=Decimal("5200.00"),
            cost_status="ok",
            gain_eur=Decimal("1800.00"),
            gain_pct=34.62,
            gain_price_eur=Decimal("1800.00"),
            gain_fx_eur=Decimal("0.00"),
            reconciliation_status="ok",
            weight_pct=15.56,
        ),
        Holding(
            asset="ETH",
            ticker="ETH",
            name="Ethereum",
            kind="crypto",
            platform="Binance",
            platform_code="binance",
            asset_class="crypto",
            quantity=Decimal("1.50"),
            currency="EUR",
            price_native=Decimal("2533.33"),
            price_eur=Decimal("2533.3333"),
            value_eur=Decimal("3800.00"),
            cost_eur=Decimal("3200.00"),
            cost_status="ok",
            gain_eur=Decimal("600.00"),
            gain_pct=18.75,
            gain_price_eur=Decimal("600.00"),
            gain_fx_eur=Decimal("0.00"),
            reconciliation_status="ok",
            weight_pct=8.44,
        ),
    ]

    price_history: dict[str, list[PricePoint]] = {
        "VWCE": _generate_series(
            as_of_date,
            35,
            Decimal("120.00"),
            [
                Decimal("0.004"),
                Decimal("-0.002"),
                Decimal("0.003"),
                Decimal("0.001"),
                Decimal("-0.003"),
            ],
        ),
        "IS3N": _generate_series(
            as_of_date,
            35,
            Decimal("30.00"),
            [
                Decimal("-0.005"),
                Decimal("0.002"),
                Decimal("-0.004"),
                Decimal("0.001"),
                Decimal("-0.002"),
            ],
        ),
        "RELIANCE": _generate_series(
            as_of_date,
            35,
            Decimal("27.50"),
            [
                Decimal("0.006"),
                Decimal("-0.004"),
                Decimal("0.005"),
                Decimal("-0.001"),
                Decimal("0.003"),
            ],
        ),
        "INF179K01XQ0": _generate_series(
            as_of_date,
            35,
            Decimal("17.60"),
            [
                Decimal("0.005"),
                Decimal("-0.002"),
                Decimal("0.004"),
                Decimal("0.002"),
                Decimal("-0.001"),
            ],
        ),
        "SGB": _generate_series(
            as_of_date,
            35,
            Decimal("66.00"),
            [
                Decimal("0.002"),
                Decimal("0.001"),
                Decimal("-0.001"),
                Decimal("0.003"),
                Decimal("0.000"),
            ],
        ),
        "BTC": _generate_series(
            as_of_date,
            35,
            Decimal("87500.00"),
            [
                Decimal("0.018"),
                Decimal("-0.012"),
                Decimal("0.022"),
                Decimal("-0.009"),
                Decimal("0.011"),
            ],
        ),
        "ETH": _generate_series(
            as_of_date,
            35,
            Decimal("2533.33"),
            [
                Decimal("0.020"),
                Decimal("-0.015"),
                Decimal("0.014"),
                Decimal("-0.010"),
                Decimal("0.008"),
            ],
        ),
    }

    net_worth_series = _generate_series(
        as_of_date,
        35,
        Decimal("45000.00"),
        [
            Decimal("0.006"),
            Decimal("-0.004"),
            Decimal("0.005"),
            Decimal("-0.002"),
            Decimal("0.003"),
        ],
    )

    open_lots = [
        OpenLot(
            platform="ibkr",
            asset="VWCE",
            ticker="VWCE",
            name="Vanguard FTSE All-World UCITS ETF",
            kind="etf",
            opened=(as_of_date - timedelta(days=610)).isoformat(),
            held_days=610,
            quantity=Decimal("150"),
            cost_eur=Decimal("16500.00"),
            current_value_eur=Decimal("18000.00"),
            unrealized_gain_eur=Decimal("1500.00"),
            cost_native=Decimal("16500.00"),
            current_value_native=Decimal("18000.00"),
            unrealized_gain_native=Decimal("1500.00"),
            currency="EUR",
        ),
        OpenLot(
            platform="ibkr",
            asset="IS3N",
            ticker="IS3N",
            name="iShares Core MSCI EM IMI UCITS ETF",
            kind="etf",
            opened=(as_of_date - timedelta(days=190)).isoformat(),
            held_days=190,
            quantity=Decimal("100"),
            cost_eur=Decimal("3450.00"),
            current_value_eur=Decimal("3000.00"),
            unrealized_gain_eur=Decimal("-450.00"),
            cost_native=Decimal("3450.00"),
            current_value_native=Decimal("3000.00"),
            unrealized_gain_native=Decimal("-450.00"),
            currency="EUR",
        ),
        OpenLot(
            platform="upstox",
            asset="INF179K01XQ0",
            ticker="INF179K01XQ0",
            name="HDFC Flexi Cap Direct Growth",
            kind="mf",
            opened=(as_of_date - timedelta(days=490)).isoformat(),
            held_days=490,
            quantity=Decimal("250"),
            cost_eur=Decimal("3600.00"),
            current_value_eur=Decimal("4400.00"),
            unrealized_gain_eur=Decimal("800.00"),
            cost_native=Decimal("327272.73"),
            current_value_native=Decimal("400000.00"),
            unrealized_gain_native=Decimal("72727.27"),
            currency="INR",
        ),
        OpenLot(
            platform="upstox",
            asset="RELIANCE",
            ticker="RELIANCE",
            name="Reliance Industries Ltd",
            kind="stock",
            opened=(as_of_date - timedelta(days=340)).isoformat(),
            held_days=340,
            quantity=Decimal("200"),
            cost_eur=Decimal("4600.00"),
            current_value_eur=Decimal("5500.00"),
            unrealized_gain_eur=Decimal("900.00"),
            cost_native=Decimal("418181.82"),
            current_value_native=Decimal("500000.00"),
            unrealized_gain_native=Decimal("81818.18"),
            currency="INR",
        ),
        OpenLot(
            platform="upstox",
            asset="SGB",
            ticker="SGB",
            name="Sovereign Gold Bond 2028",
            kind="gold",
            opened=(as_of_date - timedelta(days=520)).isoformat(),
            held_days=520,
            quantity=Decimal("50"),
            cost_eur=Decimal("2700.00"),
            current_value_eur=Decimal("3300.00"),
            unrealized_gain_eur=Decimal("600.00"),
            cost_native=Decimal("245454.55"),
            current_value_native=Decimal("300000.00"),
            unrealized_gain_native=Decimal("54545.45"),
            currency="INR",
        ),
        OpenLot(
            platform="binance",
            asset="BTC",
            ticker="BTC",
            name="Bitcoin",
            kind="crypto",
            opened=(as_of_date - timedelta(days=420)).isoformat(),
            held_days=420,
            quantity=Decimal("0.08"),
            cost_eur=Decimal("5200.00"),
            current_value_eur=Decimal("7000.00"),
            unrealized_gain_eur=Decimal("1800.00"),
            cost_native=Decimal("5200.00"),
            current_value_native=Decimal("7000.00"),
            unrealized_gain_native=Decimal("1800.00"),
            currency="EUR",
        ),
        OpenLot(
            platform="binance",
            asset="ETH",
            ticker="ETH",
            name="Ethereum",
            kind="crypto",
            opened=(as_of_date - timedelta(days=280)).isoformat(),
            held_days=280,
            quantity=Decimal("1.50"),
            cost_eur=Decimal("3200.00"),
            current_value_eur=Decimal("3800.00"),
            unrealized_gain_eur=Decimal("600.00"),
            cost_native=Decimal("3200.00"),
            current_value_native=Decimal("3800.00"),
            unrealized_gain_native=Decimal("600.00"),
            currency="EUR",
        ),
    ]

    return PortfolioSnapshot(
        as_of=as_of_iso,
        display_currency="EUR",
        fx={
            "EUR": FxRate(eur=Decimal("1.0"), as_of=as_of_iso, source="canonical"),
            "USD": FxRate(eur=Decimal("0.9200"), as_of=as_of_iso, source="ecb"),
            "INR": FxRate(eur=Decimal("0.0110"), as_of=as_of_iso, source="ecb"),
        },
        overview=OverviewSummary(
            total_eur=Decimal("45000.00"),
            today_change_eur=Decimal("185.50"),
            today_change_pct=0.41,
            cash_eur=Decimal("0.00"),
            invested_eur=Decimal("45000.00"),
            unrealized_gain_eur=Decimal("5750.00"),
            by_platform=[
                AllocationBucket(name="IBKR", value_eur=Decimal("21000.00"), weight_pct=46.67),
                AllocationBucket(name="Upstox", value_eur=Decimal("13200.00"), weight_pct=29.33),
                AllocationBucket(name="Binance", value_eur=Decimal("10800.00"), weight_pct=24.00),
            ],
            by_class=[
                AllocationBucket(name="equity", value_eur=Decimal("30900.00"), weight_pct=68.67),
                AllocationBucket(name="crypto", value_eur=Decimal("10800.00"), weight_pct=24.00),
                AllocationBucket(name="gold", value_eur=Decimal("3300.00"), weight_pct=7.33),
            ],
            by_currency=[
                AllocationBucket(name="EUR", value_eur=Decimal("31800.00"), weight_pct=70.67),
                AllocationBucket(name="INR", value_eur=Decimal("13200.00"), weight_pct=29.33),
            ],
        ),
        net_worth_series=net_worth_series,
        holdings=holdings,
        price_history=price_history,
        open_lots=open_lots,
        performance=PerformanceSummary(
            twr_pct={"1m": 3.4, "3m": 7.8, "ytd": 14.6, "1y": 16.2, "since_start": 21.5},
            by_platform=[
                PlatformPerformance(
                    platform="ibkr",
                    twr_pct={"1m": 2.1, "ytd": 11.4, "1y": 13.0},
                    xirr_pct=11.8,
                    realized_eur=Decimal("320.00"),
                    income_eur=Decimal("240.00"),
                    put_in_eur=Decimal("19600.00"),
                    taken_out_eur=Decimal("0.00"),
                ),
                PlatformPerformance(
                    platform="upstox",
                    twr_pct={"1m": 4.2, "ytd": 16.5, "1y": 18.4},
                    xirr_pct=15.9,
                    realized_eur=Decimal("440.00"),
                    income_eur=Decimal("110.00"),
                    put_in_eur=Decimal("10900.00"),
                    taken_out_eur=Decimal("0.00"),
                ),
                PlatformPerformance(
                    platform="binance",
                    twr_pct={"1m": 5.6, "ytd": 21.0, "1y": 24.1},
                    xirr_pct=22.4,
                    realized_eur=Decimal("0.00"),
                    income_eur=Decimal("45.00"),
                    put_in_eur=Decimal("8400.00"),
                    taken_out_eur=Decimal("0.00"),
                ),
            ],
            benchmarks={"URTH": {"1m": 2.4, "ytd": 12.1}, "^NSEI": {"1m": 3.1, "ytd": 14.0}},
            xirr_pct=14.8,
            realized_eur=Decimal("760.00"),
            income_total_eur=Decimal("395.00"),
            put_in_eur=Decimal("38900.00"),
            taken_out_eur=Decimal("0.00"),
        ),
        lookthrough=LookthroughSummary(
            coverage_pct=82.5,
            top_holdings=[
                LookthroughHolding(
                    name="Apple Inc", ticker="AAPL", weight_pct=3.1, value_eur=Decimal("1395.00")
                ),
                LookthroughHolding(
                    name="Microsoft Corp",
                    ticker="MSFT",
                    weight_pct=2.8,
                    value_eur=Decimal("1260.00"),
                ),
                LookthroughHolding(
                    name="Reliance Industries Ltd",
                    ticker="RELIANCE",
                    weight_pct=12.9,
                    value_eur=Decimal("5805.00"),
                ),
            ],
            sectors={
                "Information Technology": 24.5,
                "Financials": 18.2,
                "Energy": 14.1,
                "Industrials": 11.4,
                "Consumer Discretionary": 10.3,
            },
            countries={
                "United States": 36.2,
                "India": 32.8,
                "Japan": 5.4,
                "United Kingdom": 3.6,
                "Taiwan": 3.2,
            },
            overlap_pairs=[
                OverlapPair(
                    fund_a="VWCE",
                    fund_b="IS3N",
                    overlap_pct=10.4,
                    shared_holdings=[
                        "TSM",
                        "Tencent",
                        "Samsung Electronics",
                        "Reliance Industries",
                    ],
                )
            ],
        ),
        rebalance=RebalanceSummary(
            targets_set=True,
            total_eur=Decimal("45000.00"),
            buckets=[
                RebalanceBucket(
                    asset_class="equity",
                    current_eur=Decimal("30900.00"),
                    current_pct=68.67,
                    target_pct=60.0,
                    gap_pct=8.67,
                    shortfall_eur=Decimal("-3900.00"),
                ),
                RebalanceBucket(
                    asset_class="debt",
                    current_eur=Decimal("0.00"),
                    current_pct=0.0,
                    target_pct=15.0,
                    gap_pct=-15.0,
                    shortfall_eur=Decimal("6750.00"),
                ),
                RebalanceBucket(
                    asset_class="gold",
                    current_eur=Decimal("3300.00"),
                    current_pct=7.33,
                    target_pct=15.0,
                    gap_pct=-7.67,
                    shortfall_eur=Decimal("3450.00"),
                ),
                RebalanceBucket(
                    asset_class="crypto",
                    current_eur=Decimal("10800.00"),
                    current_pct=24.0,
                    target_pct=10.0,
                    gap_pct=14.0,
                    shortfall_eur=Decimal("-6300.00"),
                ),
            ],
        ),
        goals=[
            GoalItem(
                name="FIRE 2040",
                kind="fire",
                target_eur=Decimal("600000.00"),
                current_eur=Decimal("45000.00"),
                annual_expenses_eur=Decimal("24000.00"),
                withdrawal_rate_pct=4.0,
                monthly_contribution_eur=Decimal("1500.00"),
                expected_return_pct=8.0,
                target_date="2040-11-25",
                progress_pct=7.5,
                reach_date="2040-06-01",
                on_track=True,
            ),
            GoalItem(
                name="House Down Payment",
                kind="target",
                target_eur=Decimal("80000.00"),
                current_eur=Decimal("45000.00"),
                monthly_contribution_eur=Decimal("800.00"),
                expected_return_pct=5.5,
                target_date="2029-11-25",
                progress_pct=56.25,
                reach_date="2029-08-01",
                on_track=True,
            ),
        ],
        tax=TaxReportSummary(
            calendar_eur=CalendarTaxSummary(
                year=2026,
                realized_stcg_eur=Decimal("120.00"),
                realized_ltcg_eur=Decimal("640.00"),
                realized_total_eur=Decimal("760.00"),
                income_eur=Decimal("395.00"),
                fees_eur=Decimal("42.50"),
                withholding_tax_eur=Decimal("36.00"),
                complete=True,
            ),
            india_fy=IndiaFyTaxSummary(
                fy_label="2026-27",
                stcg_inr=Decimal("0.00"),
                ltcg_inr=Decimal("40000.00"),
                ltcg_exemption_inr=Decimal("125000.00"),
                ltcg_remaining_headroom_inr=Decimal("85000.00"),
                complete=True,
            ),
            unreconciled_assets=[],
            notes=["All open lots reconciled across IBKR, Upstox, and Binance."],
        ),
        income=IncomeSummary(
            ytd_eur=Decimal("395.00"),
            annual_eur=Decimal("420.00"),
            dividends_eur=Decimal("285.00"),
            interest_eur=Decimal("65.00"),
            rewards_eur=Decimal("45.00"),
            tax_eur=Decimal("36.00"),
            fees_eur=Decimal("42.50"),
            top_assets=[
                IncomeAssetItem(
                    asset="VWCE",
                    name="Vanguard FTSE All-World UCITS ETF",
                    amount_eur=Decimal("210.00"),
                    kind="dividend",
                ),
                IncomeAssetItem(
                    asset="RELIANCE",
                    name="Reliance Industries Ltd",
                    amount_eur=Decimal("75.00"),
                    kind="dividend",
                ),
                IncomeAssetItem(
                    asset="SGB",
                    name="Sovereign Gold Bond 2028",
                    amount_eur=Decimal("65.00"),
                    kind="interest",
                ),
            ],
        ),
        sips=[
            SipItem(
                fund="HDFC Flexi Cap Direct Growth",
                asset="INF179K01XQ0",
                frequency="monthly",
                amount_inr=Decimal("25000.00"),
                status="active",
                next_instalment="2026-12-05",
            )
        ],
        alerts=[
            AlertItem(
                severity="warning",
                kind="rebalance_drift",
                title="Crypto allocation above target",
                message="Crypto weight is 24.0% vs 10.0% target (+14.0% drift).",
                count=1,
                created_at=as_of_iso,
            )
        ],
        recent_transactions=[
            TransactionItem(
                date="2026-11-05",
                platform="upstox",
                kind="buy",
                asset="INF179K01XQ0",
                quantity=Decimal("15.625"),
                amount_eur=Decimal("275.00"),
                currency="INR",
                amount_native=Decimal("25000.00"),
            ),
            TransactionItem(
                date="2026-11-12",
                platform="ibkr",
                kind="buy",
                asset="VWCE",
                quantity=Decimal("10"),
                amount_eur=Decimal("1200.00"),
                currency="EUR",
                amount_native=Decimal("1200.00"),
            ),
        ],
    )


def _safe_decimal(value: Any, default: Decimal = Decimal("0.00")) -> Decimal:
    """Convert raw numeric/string value to a finite Decimal or default."""
    if value is None:
        return default
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return default
    return dec if dec.is_finite() else default


def _build_buckets(
    holdings: list[dict[str, Any]],
    total_eur: Decimal,
    key: str,
) -> list[dict[str, Any]]:
    """Aggregate holding values into AllocationBucket dicts."""
    if total_eur <= Decimal("0"):
        return []
    totals: dict[str, Decimal] = {}
    for item in holdings:
        label = str(item.get(key) or "unknown")
        totals[label] = totals.get(label, Decimal("0")) + _safe_decimal(item.get("value_eur"))
    return [
        {
            "name": name,
            "value_eur": str(val.quantize(Decimal("0.01"))),
            "weight_pct": round(float(val / total_eur * Decimal("100")), 2),
        }
        for name, val in sorted(totals.items(), key=lambda entry: entry[1], reverse=True)
        if val > Decimal("0")
    ]


def _unwrap_snapshot_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Unwrap nested Sangam export envelopes if present."""
    for wrapper_key in ("snapshot", "portfolio", "data"):
        if wrapper_key in raw and "overview" not in raw and "holdings" not in raw:
            nested = raw[wrapper_key]
            if isinstance(nested, dict):
                return dict(nested)
    return dict(raw)


def parse_snapshot_payload(payload: dict[str, Any]) -> PortfolioSnapshot:
    """Normalize a Sangam JSON payload and validate it into a ``PortfolioSnapshot``."""
    data = _unwrap_snapshot_dict(payload)

    if "display_currency" not in data and "base_currency" in data:
        data["display_currency"] = data["base_currency"]
    if "as_of" not in data:
        if "generated_at" in data:
            data["as_of"] = data["generated_at"]
        elif "timestamp" in data:
            data["as_of"] = data["timestamp"]

    if "recent_transactions" not in data and "transactions" in data:
        data["recent_transactions"] = data["transactions"]
    raw_tx = data.get("recent_transactions")
    if isinstance(raw_tx, list) and len(raw_tx) > _MAX_RECENT_TRANSACTIONS:
        data["recent_transactions"] = raw_tx[:_MAX_RECENT_TRANSACTIONS]

    raw_holdings = data.get("holdings")
    normalized_holdings: list[dict[str, Any]] = []
    if isinstance(raw_holdings, list):
        for item in raw_holdings:
            if not isinstance(item, dict):
                continue
            holding = dict(item)
            if "asset" not in holding:
                holding["asset"] = holding.get("ticker") or holding.get("name") or ""
            if "ticker" not in holding:
                holding["ticker"] = holding["asset"]
            if "platform_code" not in holding and "platform" in holding:
                holding["platform_code"] = str(holding["platform"]).strip().lower()
            if "platform" not in holding and "platform_code" in holding:
                holding["platform"] = str(holding["platform_code"]).strip().upper()
            normalized_holdings.append(holding)
        data["holdings"] = normalized_holdings

    if "overview" not in data:
        total_eur = sum(
            (_safe_decimal(h.get("value_eur")) for h in normalized_holdings),
            Decimal("0.00"),
        )
        data["overview"] = {
            "total_eur": str(total_eur.quantize(Decimal("0.01"))),
            "invested_eur": str(total_eur.quantize(Decimal("0.01"))),
            "by_platform": _build_buckets(normalized_holdings, total_eur, "platform"),
            "by_class": _build_buckets(normalized_holdings, total_eur, "asset_class"),
            "by_currency": _build_buckets(normalized_holdings, total_eur, "currency"),
        }
    elif isinstance(data["overview"], dict):
        overview = dict(data["overview"])
        if "total_eur" not in overview and "total_value_eur" in overview:
            overview["total_eur"] = overview["total_value_eur"]
        data["overview"] = overview

    return PortfolioSnapshot.model_validate(data)


def parse_snapshot_csv(raw_csv: str) -> PortfolioSnapshot:
    """Parse a flat Sangam/broker holdings CSV export into a canonical ``PortfolioSnapshot``."""
    stripped = raw_csv.strip()
    if not stripped:
        raise ValueError("Snapshot CSV must not be empty")

    reader = csv.DictReader(io.StringIO(stripped))
    if not reader.fieldnames:
        raise ValueError("Snapshot CSV is missing header columns")

    holdings: list[dict[str, Any]] = []
    as_of_val: str | None = None
    display_ccy = "EUR"

    for row in reader:
        norm = {
            (k or "").strip().lower(): (v or "").strip()
            for k, v in row.items()
            if k is not None
        }
        if not any(norm.values()):
            continue

        if as_of_val is None and norm.get("as_of"):
            as_of_val = norm["as_of"]
        if norm.get("display_currency"):
            display_ccy = norm["display_currency"].upper()

        asset = norm.get("asset") or norm.get("ticker") or norm.get("symbol") or ""
        ticker = norm.get("ticker") or norm.get("symbol") or asset
        name = norm.get("name") or asset or ticker
        if not asset:
            continue

        qty = _safe_decimal(norm.get("quantity"), Decimal("0"))
        price_eur = _safe_decimal(norm.get("price_eur"), Decimal("0"))
        raw_val = norm.get("value_eur")
        value_eur = (
            _safe_decimal(raw_val)
            if raw_val
            else (qty * price_eur).quantize(Decimal("0.01"))
        )

        platform = norm.get("platform") or "Imported"
        platform_code = norm.get("platform_code") or platform.lower()

        entry: dict[str, Any] = {
            "asset": asset,
            "ticker": ticker,
            "name": name,
            "kind": norm.get("kind") or "stock",
            "platform": platform,
            "platform_code": platform_code,
            "asset_class": norm.get("asset_class") or "equity",
            "quantity": str(qty),
            "currency": (norm.get("currency") or "EUR").upper(),
            "price_eur": str(price_eur),
            "value_eur": str(value_eur),
            "cost_status": norm.get("cost_status") or "ok",
            "reconciliation_status": norm.get("reconciliation_status") or "ok",
        }
        if norm.get("price_native"):
            entry["price_native"] = str(_safe_decimal(norm["price_native"]))
        if norm.get("cost_eur"):
            entry["cost_eur"] = str(_safe_decimal(norm["cost_eur"]))
        if norm.get("gain_eur"):
            entry["gain_eur"] = str(_safe_decimal(norm["gain_eur"]))
        if norm.get("gain_pct"):
            try:
                entry["gain_pct"] = float(norm["gain_pct"])
            except ValueError:
                pass
        if norm.get("isin"):
            entry["isin"] = norm["isin"]
        holdings.append(entry)

    if not holdings:
        raise ValueError("Snapshot CSV contains no valid holding rows")

    payload: dict[str, Any] = {
        "as_of": as_of_val,
        "display_currency": display_ccy,
        "holdings": holdings,
    }
    return parse_snapshot_payload(payload)


def load_snapshot_from_file(path: Path | str) -> PortfolioSnapshot:
    """Load and validate a ``PortfolioSnapshot`` from a local JSON or CSV file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {file_path}")
    raw_text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".csv":
        return parse_snapshot_csv(raw_text)
    parsed: Any = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("Snapshot JSON must be an object")
    return parse_snapshot_payload(parsed)


def _resolve_bridge_url(base_url: str) -> str:
    """Validate bridge URL (no embedded secrets) and append default snapshot path if needed."""
    cleaned = base_url.strip()
    if not cleaned:
        raise ValueError("Bridge base_url must not be empty")
    parts = urlsplit(cleaned)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("Bridge base_url must be an http:// or https:// URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Bridge base_url must not embed credentials")
    if parts.path in {"", "/"}:
        return urlunsplit(
            (parts.scheme, parts.netloc, "/api/assistant/snapshot", parts.query, parts.fragment)
        )
    return cleaned


def fetch_snapshot_from_bridge(base_url: str, timeout_seconds: float = 15.0) -> PortfolioSnapshot:
    """Fetch a read-only ``PortfolioSnapshot`` over HTTP from a running Sangam bridge."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
        raise ValueError("timeout_seconds must be a positive finite number")
    target_url = _resolve_bridge_url(base_url)
    with httpx.Client(timeout=timeout_seconds, follow_redirects=False) as client:
        response = client.get(target_url, headers={"Accept": "application/json"})
        response.raise_for_status()
        payload: Any = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Bridge snapshot response JSON must be an object")
    return parse_snapshot_payload(payload)


__all__ = [
    "build_demo_snapshot",
    "fetch_snapshot_from_bridge",
    "load_snapshot_from_file",
    "parse_snapshot_csv",
    "parse_snapshot_payload",
]
