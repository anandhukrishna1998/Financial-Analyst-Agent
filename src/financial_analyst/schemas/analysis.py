"""Deterministic quantitative finance output schemas."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from financial_analyst.schemas.portfolio import (
    FiniteDecimal,
    FiniteFloat,
    NonNegativeDecimal,
)


class RiskMetrics(BaseModel):
    """Portfolio risk, concentration, correlation, and tail-risk metrics."""

    model_config = ConfigDict(extra="ignore")

    as_of: str | None = None
    observations: int = Field(default=0, ge=0)
    risk_free_rate_pct: FiniteFloat = 3.0
    annualized_return_pct: FiniteFloat | None = None
    annualized_volatility_pct: FiniteFloat | None = None
    sharpe_ratio: FiniteFloat | None = None
    sortino_ratio: FiniteFloat | None = None
    max_drawdown_pct: FiniteFloat | None = None
    calmar_ratio: FiniteFloat | None = None
    var_95_daily_pct: FiniteFloat | None = None
    cvar_95_daily_pct: FiniteFloat | None = None
    hhi: FiniteFloat = 0.0
    effective_holdings: FiniteFloat = 0.0
    top_holding_weight_pct: FiniteFloat = 0.0
    top_3_weight_pct: FiniteFloat = 0.0
    top_5_weight_pct: FiniteFloat = 0.0
    diversification_ratio: FiniteFloat | None = None
    broker_concentration: dict[str, FiniteFloat] = Field(default_factory=dict)
    currency_concentration: dict[str, FiniteFloat] = Field(default_factory=dict)
    sector_concentration: dict[str, FiniteFloat] = Field(default_factory=dict)
    correlation_matrix: dict[str, dict[str, FiniteFloat]] = Field(default_factory=dict)
    insufficient_history_assets: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class MoverItem(BaseModel):
    """Asset price movement over a lookback window."""

    model_config = ConfigDict(extra="ignore")

    asset: str
    ticker: str
    name: str
    platform: str
    change_pct: FiniteFloat
    change_eur: FiniteDecimal
    start_price_eur: NonNegativeDecimal
    end_price_eur: NonNegativeDecimal
    days: int = Field(ge=1)


class NewCashAllocation(BaseModel):
    """Zero-sell new-cash allocation to an underweight asset class."""

    model_config = ConfigDict(extra="ignore")

    asset_class: str
    amount_eur: NonNegativeDecimal
    candidate_assets: list[str] = Field(default_factory=list)


class RebalanceTrade(BaseModel):
    """Buy/sell action in a full target rebalance schedule."""

    model_config = ConfigDict(extra="ignore")

    asset_class: str
    action: Literal["buy", "sell"]
    amount_eur: NonNegativeDecimal
    current_pct: FiniteFloat
    target_pct: FiniteFloat
    gap_pct: FiniteFloat
    candidate_assets: list[str] = Field(default_factory=list)
    tax_note: str | None = None


class RebalancePlan(BaseModel):
    """Actionable new-cash and full-rebalance schedules."""

    model_config = ConfigDict(extra="ignore")

    targets_set: bool = False
    total_portfolio_eur: NonNegativeDecimal = Decimal("0.00")
    add_eur: NonNegativeDecimal = Decimal("0.00")
    max_drift_pct: FiniteFloat = 0.0
    new_cash_allocations: list[NewCashAllocation] = Field(default_factory=list)
    full_rebalance_trades: list[RebalanceTrade] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class TaxLotCandidate(BaseModel):
    """Open tax lot flagged for gain harvesting, loss harvesting, or ST->LT wait."""

    model_config = ConfigDict(extra="ignore")

    platform: str
    asset: str
    ticker: str
    opened: str
    held_days: int = Field(ge=0)
    term: Literal["short_term", "long_term"]
    quantity: NonNegativeDecimal
    gain_eur: FiniteDecimal
    gain_native: FiniteDecimal | None = None
    currency: str = "EUR"
    days_to_long_term: int | None = None
    action: Literal["harvest_gain", "harvest_loss", "hold_for_long_term"]
    rationale: str = ""


class IndiaFyTaxPlan(BaseModel):
    """India FY (INR) tax-gain/loss harvesting and 45-day ST->LT watch."""

    model_config = ConfigDict(extra="ignore")

    fy_label: str = "2026-27"
    ltcg_exemption_inr: NonNegativeDecimal = Decimal("125000")
    ltcg_remaining_headroom_inr: FiniteDecimal = Decimal("125000")
    gain_harvest_candidates: list[TaxLotCandidate] = Field(default_factory=list)
    loss_harvest_candidates: list[TaxLotCandidate] = Field(default_factory=list)
    near_long_term_watch: list[TaxLotCandidate] = Field(default_factory=list)
    estimated_harvestable_ltcg_inr: NonNegativeDecimal = Decimal("0")
    notes: list[str] = Field(default_factory=list)


class EurTaxPlan(BaseModel):
    """IBKR/Binance (EUR) tax-loss harvesting and holding-period watch."""

    model_config = ConfigDict(extra="ignore")

    loss_harvest_candidates: list[TaxLotCandidate] = Field(default_factory=list)
    near_long_term_watch: list[TaxLotCandidate] = Field(default_factory=list)
    total_harvestable_loss_eur: NonNegativeDecimal = Decimal("0")
    notes: list[str] = Field(default_factory=list)


class TaxHarvestReport(BaseModel):
    """Jurisdiction-isolated tax harvesting report."""

    model_config = ConfigDict(extra="ignore")

    as_of: str | None = None
    india_fy: IndiaFyTaxPlan = Field(default_factory=IndiaFyTaxPlan)
    eur_bucket: EurTaxPlan = Field(default_factory=EurTaxPlan)
    excluded_unreconciled_assets: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MonteCarloResult(BaseModel):
    """Goal / FIRE Monte Carlo simulation summary."""

    model_config = ConfigDict(extra="ignore")

    goal_name: str
    goal_kind: str
    target_eur: NonNegativeDecimal
    current_eur: NonNegativeDecimal
    horizon_months: int = Field(ge=1)
    paths: int = Field(ge=1)
    expected_return_pct: FiniteFloat
    annual_volatility_pct: FiniteFloat
    monthly_contribution_eur: NonNegativeDecimal
    success_probability_pct: FiniteFloat
    p10_eur: NonNegativeDecimal
    p50_eur: NonNegativeDecimal
    p90_eur: NonNegativeDecimal
    median_reach_months: int | None = None
    required_monthly_contribution_80pct: NonNegativeDecimal


class FullQuantAnalysis(BaseModel):
    """Combined deterministic output across all quant engines."""

    model_config = ConfigDict(extra="ignore")

    as_of: str | None = None
    risk: RiskMetrics
    movers_7d: list[MoverItem] = Field(default_factory=list)
    rebalance: RebalancePlan
    tax: TaxHarvestReport
    monte_carlo: list[MonteCarloResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)


__all__ = [
    "EurTaxPlan",
    "FullQuantAnalysis",
    "IndiaFyTaxPlan",
    "MonteCarloResult",
    "MoverItem",
    "NewCashAllocation",
    "RebalancePlan",
    "RebalanceTrade",
    "RiskMetrics",
    "TaxHarvestReport",
    "TaxLotCandidate",
]
