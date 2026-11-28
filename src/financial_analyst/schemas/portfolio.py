"""Canonical Sangam portfolio snapshot schemas in EUR."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _validate_finite_decimal(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("Decimal value must be finite")
    return value


def _validate_non_negative_decimal(value: Decimal) -> Decimal:
    _validate_finite_decimal(value)
    if value < Decimal("0"):
        raise ValueError("Decimal value must be non-negative")
    return value


def _validate_positive_decimal(value: Decimal) -> Decimal:
    _validate_finite_decimal(value)
    if value <= Decimal("0"):
        raise ValueError("Decimal value must be strictly positive")
    return value


def _validate_finite_float(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Float value must be finite")
    return value


FiniteDecimal = Annotated[Decimal, AfterValidator(_validate_finite_decimal)]
NonNegativeDecimal = Annotated[Decimal, AfterValidator(_validate_non_negative_decimal)]
PositiveDecimal = Annotated[Decimal, AfterValidator(_validate_positive_decimal)]
FiniteFloat = Annotated[float, AfterValidator(_validate_finite_float)]


class PricePoint(BaseModel):
    """Single historical valuation or closing price point in EUR."""

    model_config = ConfigDict(extra="ignore")

    date: str
    value_eur: NonNegativeDecimal


class FxRate(BaseModel):
    """FX conversion metadata relative to canonical EUR."""

    model_config = ConfigDict(extra="ignore")

    eur: PositiveDecimal
    as_of: str | None = None
    source: str | None = None


def lookup_fx_rate(fx_rates: dict[str, FxRate], currency: str | None) -> FxRate | None:
    """Case-insensitive FX rate lookup against a snapshot ``fx`` mapping."""
    ccy = (currency or "").strip().upper()
    if not ccy or not fx_rates:
        return None
    direct = fx_rates.get(ccy)
    if direct is not None:
        return direct
    for key, rate in fx_rates.items():
        if key.strip().upper() == ccy:
            return rate
    return None


class AllocationBucket(BaseModel):
    """Named allocation slice in canonical EUR."""

    model_config = ConfigDict(extra="ignore")

    name: str
    value_eur: NonNegativeDecimal
    weight_pct: FiniteFloat


class OverviewSummary(BaseModel):
    """High-level portfolio valuation and allocation breakdown in EUR."""

    model_config = ConfigDict(extra="ignore")

    total_eur: NonNegativeDecimal
    today_change_eur: FiniteDecimal = Decimal("0.00")
    today_change_pct: FiniteFloat | None = None
    cash_eur: NonNegativeDecimal = Decimal("0.00")
    invested_eur: NonNegativeDecimal = Decimal("0.00")
    unrealized_gain_eur: FiniteDecimal = Decimal("0.00")
    by_platform: list[AllocationBucket] = Field(default_factory=list)
    by_class: list[AllocationBucket] = Field(default_factory=list)
    by_currency: list[AllocationBucket] = Field(default_factory=list)


class Holding(BaseModel):
    """Sanitized single holding across IBKR, Upstox, or Binance."""

    model_config = ConfigDict(extra="ignore")

    asset: str
    ticker: str
    name: str
    kind: str
    platform: str
    platform_code: str
    asset_class: str = "equity"
    quantity: NonNegativeDecimal
    currency: str = "EUR"
    price_native: NonNegativeDecimal | None = None
    price_eur: NonNegativeDecimal
    value_eur: NonNegativeDecimal
    cost_eur: NonNegativeDecimal | None = None
    cost_status: str = "ok"
    gain_eur: FiniteDecimal | None = None
    gain_pct: FiniteFloat | None = None
    gain_price_eur: FiniteDecimal | None = None
    gain_fx_eur: FiniteDecimal | None = None
    reconciliation_status: str = "ok"
    weight_pct: FiniteFloat | None = None
    isin: str | None = None


class OpenLot(BaseModel):
    """Reconciled open FIFO tax lot."""

    model_config = ConfigDict(extra="ignore")

    platform: str
    asset: str
    ticker: str
    name: str | None = None
    kind: str | None = None
    opened: str
    held_days: int = Field(ge=0)
    quantity: NonNegativeDecimal
    cost_eur: NonNegativeDecimal
    current_value_eur: NonNegativeDecimal
    unrealized_gain_eur: FiniteDecimal
    cost_native: NonNegativeDecimal | None = None
    current_value_native: NonNegativeDecimal | None = None
    unrealized_gain_native: FiniteDecimal | None = None
    currency: str = "EUR"


class PlatformPerformance(BaseModel):
    """Per-broker performance metrics in canonical EUR."""

    model_config = ConfigDict(extra="ignore")

    platform: str
    twr_pct: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    xirr_pct: FiniteFloat | None = None
    realized_eur: FiniteDecimal = Decimal("0.00")
    income_eur: FiniteDecimal = Decimal("0.00")
    put_in_eur: NonNegativeDecimal = Decimal("0.00")
    taken_out_eur: NonNegativeDecimal = Decimal("0.00")


class PerformanceSummary(BaseModel):
    """Portfolio-wide and per-platform return & cashflow performance."""

    model_config = ConfigDict(extra="ignore")

    twr_pct: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    by_platform: list[PlatformPerformance] = Field(default_factory=list)
    benchmarks: dict[str, dict[str, FiniteFloat | None]] = Field(default_factory=dict)
    xirr_pct: FiniteFloat | None = None
    realized_eur: FiniteDecimal = Decimal("0.00")
    income_total_eur: FiniteDecimal = Decimal("0.00")
    put_in_eur: NonNegativeDecimal = Decimal("0.00")
    taken_out_eur: NonNegativeDecimal = Decimal("0.00")
    platform_series: dict[str, list[PricePoint]] = Field(default_factory=dict)


class LookthroughHolding(BaseModel):
    """Underlying security exposed by fund X-ray look-through."""

    model_config = ConfigDict(extra="ignore")

    name: str
    ticker: str | None = None
    weight_pct: FiniteFloat
    value_eur: NonNegativeDecimal | None = None


class OverlapPair(BaseModel):
    """Pairwise fund/ETF overlap percentage."""

    model_config = ConfigDict(extra="ignore")

    fund_a: str
    fund_b: str
    overlap_pct: FiniteFloat
    shared_holdings: list[str] = Field(default_factory=list)


class LookthroughSummary(BaseModel):
    """X-ray look-through exposure across underlying equities, sectors, and countries."""

    model_config = ConfigDict(extra="ignore")

    coverage_pct: FiniteFloat = 0.0
    top_holdings: list[LookthroughHolding] = Field(default_factory=list)
    sectors: dict[str, FiniteFloat] = Field(default_factory=dict)
    countries: dict[str, FiniteFloat] = Field(default_factory=dict)
    overlap_pairs: list[OverlapPair] = Field(default_factory=list)


class RebalanceBucket(BaseModel):
    """Current vs target allocation for a single asset class."""

    model_config = ConfigDict(extra="ignore")

    asset_class: str
    current_eur: NonNegativeDecimal
    current_pct: FiniteFloat
    target_pct: FiniteFloat
    gap_pct: FiniteFloat
    shortfall_eur: FiniteDecimal


class RebalanceSummary(BaseModel):
    """Target allocation state and drift metrics."""

    model_config = ConfigDict(extra="ignore")

    targets_set: bool = False
    total_eur: NonNegativeDecimal = Decimal("0.00")
    buckets: list[RebalanceBucket] = Field(default_factory=list)


class GoalItem(BaseModel):
    """Target or FIRE financial goal tracked in Sangam."""

    model_config = ConfigDict(extra="ignore")

    name: str
    kind: str
    target_eur: NonNegativeDecimal
    current_eur: NonNegativeDecimal | None = None
    annual_expenses_eur: NonNegativeDecimal | None = None
    withdrawal_rate_pct: FiniteFloat | None = None
    monthly_contribution_eur: NonNegativeDecimal = Decimal("0.00")
    expected_return_pct: FiniteFloat = 7.0
    target_date: str | None = None
    progress_pct: FiniteFloat = 0.0
    reach_date: str | None = None
    on_track: bool | None = None


class CalendarTaxSummary(BaseModel):
    """Calendar-year realized gains, income, and costs in EUR."""

    model_config = ConfigDict(extra="ignore")

    year: int | None = None
    realized_stcg_eur: FiniteDecimal = Decimal("0.00")
    realized_ltcg_eur: FiniteDecimal = Decimal("0.00")
    realized_total_eur: FiniteDecimal = Decimal("0.00")
    income_eur: FiniteDecimal = Decimal("0.00")
    fees_eur: NonNegativeDecimal = Decimal("0.00")
    withholding_tax_eur: NonNegativeDecimal = Decimal("0.00")
    complete: bool = True


class IndiaFyTaxSummary(BaseModel):
    """India financial-year realized capital gains and LTCG headroom in INR."""

    model_config = ConfigDict(extra="ignore")

    fy_label: str = "2026-27"
    stcg_inr: FiniteDecimal = Decimal("0.00")
    ltcg_inr: FiniteDecimal = Decimal("0.00")
    ltcg_exemption_inr: NonNegativeDecimal = Decimal("125000.00")
    ltcg_remaining_headroom_inr: FiniteDecimal = Decimal("125000.00")
    complete: bool = True


class TaxReportSummary(BaseModel):
    """Jurisdiction-separated tax summary."""

    model_config = ConfigDict(extra="ignore")

    calendar_eur: CalendarTaxSummary = Field(default_factory=CalendarTaxSummary)
    india_fy: IndiaFyTaxSummary = Field(default_factory=IndiaFyTaxSummary)
    unreconciled_assets: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class IncomeAssetItem(BaseModel):
    """Top income-producing holding entry."""

    model_config = ConfigDict(extra="ignore")

    asset: str
    name: str
    amount_eur: FiniteDecimal
    kind: str = "dividend"


class IncomeSummary(BaseModel):
    """Dividends, interest, staking rewards, taxes, and fees in EUR."""

    model_config = ConfigDict(extra="ignore")

    ytd_eur: FiniteDecimal = Decimal("0.00")
    annual_eur: FiniteDecimal = Decimal("0.00")
    dividends_eur: FiniteDecimal = Decimal("0.00")
    interest_eur: FiniteDecimal = Decimal("0.00")
    rewards_eur: FiniteDecimal = Decimal("0.00")
    tax_eur: NonNegativeDecimal = Decimal("0.00")
    fees_eur: NonNegativeDecimal = Decimal("0.00")
    top_assets: list[IncomeAssetItem] = Field(default_factory=list)


class SipItem(BaseModel):
    """Active or paused Upstox mutual fund SIP in INR."""

    model_config = ConfigDict(extra="ignore")

    fund: str
    asset: str
    frequency: str
    amount_inr: NonNegativeDecimal
    status: str = "active"
    next_instalment: str | None = None


class AlertItem(BaseModel):
    """Active or recent portfolio alert."""

    model_config = ConfigDict(extra="ignore")

    severity: str
    kind: str
    title: str
    message: str
    count: int = Field(default=1, ge=1)
    created_at: str | None = None


class TransactionItem(BaseModel):
    """Sanitized recent transaction row without raw broker payloads."""

    model_config = ConfigDict(extra="ignore")

    date: str
    platform: str
    kind: str
    asset: str | None = None
    quantity: NonNegativeDecimal | None = None
    amount_eur: FiniteDecimal
    currency: str = "EUR"
    amount_native: FiniteDecimal | None = None


class PortfolioSnapshot(BaseModel):
    """Canonical read-only portfolio snapshot shared between Sangam and Financial-Analyst."""

    model_config = ConfigDict(extra="ignore")

    as_of: str | None = None
    display_currency: str = "EUR"
    fx: dict[str, FxRate] = Field(default_factory=dict)
    overview: OverviewSummary
    net_worth_series: list[PricePoint] = Field(default_factory=list)
    holdings: list[Holding] = Field(default_factory=list)
    price_history: dict[str, list[PricePoint]] = Field(default_factory=dict)
    open_lots: list[OpenLot] = Field(default_factory=list)
    performance: PerformanceSummary = Field(default_factory=PerformanceSummary)
    lookthrough: LookthroughSummary = Field(default_factory=LookthroughSummary)
    rebalance: RebalanceSummary = Field(default_factory=RebalanceSummary)
    goals: list[GoalItem] = Field(default_factory=list)
    tax: TaxReportSummary = Field(default_factory=TaxReportSummary)
    income: IncomeSummary = Field(default_factory=IncomeSummary)
    sips: list[SipItem] = Field(default_factory=list)
    alerts: list[AlertItem] = Field(default_factory=list)
    recent_transactions: list[TransactionItem] = Field(default_factory=list, max_length=100)


__all__ = [
    "AlertItem",
    "AllocationBucket",
    "CalendarTaxSummary",
    "FiniteDecimal",
    "FiniteFloat",
    "FxRate",
    "GoalItem",
    "Holding",
    "IncomeAssetItem",
    "IncomeSummary",
    "IndiaFyTaxSummary",
    "LookthroughHolding",
    "LookthroughSummary",
    "NonNegativeDecimal",
    "OpenLot",
    "OverlapPair",
    "OverviewSummary",
    "PerformanceSummary",
    "PlatformPerformance",
    "PortfolioSnapshot",
    "PositiveDecimal",
    "PricePoint",
    "RebalanceBucket",
    "RebalanceSummary",
    "SipItem",
    "TaxReportSummary",
    "TransactionItem",
    "lookup_fx_rate",
]
