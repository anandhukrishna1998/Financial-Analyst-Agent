"""Curated read-only ETF/fund screener for underweight portfolio asset classes."""

from __future__ import annotations

from decimal import Decimal

from financial_analyst.connectors.market_data import MarketDataTool
from financial_analyst.schemas.analysis import (
    RebalancePlan,
    ScreenerCandidate,
    ScreenerReport,
)
from financial_analyst.schemas.portfolio import PortfolioSnapshot

_CATALOG: dict[str, tuple[ScreenerCandidate, ...]] = {
    "debt": (
        ScreenerCandidate(
            symbol="AGGH.DE",
            name="iShares Core Global Aggregate Bond UCITS ETF EUR-Hedged",
            asset_class="debt",
            domicile_market="eu_ucits",
            currency="EUR",
            ter_pct=0.10,
            distribution="accumulating",
            role_summary="Core investment-grade global bond ballast hedged to EUR (IBKR).",
        ),
        ScreenerCandidate(
            symbol="XEON.DE",
            name="Xtrackers II EUR Overnight Rate Swap UCITS ETF",
            asset_class="debt",
            domicile_market="eu_ucits",
            currency="EUR",
            ter_pct=0.10,
            distribution="accumulating",
            role_summary="Low-duration EUR money-market cash/debt buffer (IBKR).",
        ),
        ScreenerCandidate(
            symbol="LIQUIDBEES.NS",
            name="Nippon India ETF Liquid BeES",
            asset_class="debt",
            domicile_market="india_nse",
            currency="INR",
            ter_pct=0.65,
            distribution="distributing",
            role_summary="Overnight INR liquid debt ETF for Upstox parking.",
        ),
    ),
    "gold": (
        ScreenerCandidate(
            symbol="SGLD.L",
            name="Invesco Physical Gold ETC",
            asset_class="gold",
            domicile_market="eu_ucits",
            currency="EUR",
            ter_pct=0.12,
            distribution="accumulating",
            role_summary="Physically backed European gold ETC (IBKR).",
        ),
        ScreenerCandidate(
            symbol="GOLDBEES.NS",
            name="Nippon India ETF Gold BeES",
            asset_class="gold",
            domicile_market="india_nse",
            currency="INR",
            ter_pct=0.79,
            distribution="growth",
            role_summary="Liquid NSE-listed domestic gold ETF (Upstox).",
        ),
    ),
    "equity": (
        ScreenerCandidate(
            symbol="VWCE.DE",
            name="Vanguard FTSE All-World UCITS ETF",
            asset_class="equity",
            domicile_market="eu_ucits",
            currency="EUR",
            ter_pct=0.22,
            distribution="accumulating",
            role_summary="Broad developed + EM global equity core ETF (IBKR).",
        ),
        ScreenerCandidate(
            symbol="NIFTYBEES.NS",
            name="Nippon India ETF Nifty 50 BeES",
            asset_class="equity",
            domicile_market="india_nse",
            currency="INR",
            ter_pct=0.04,
            distribution="growth",
            role_summary="Ultra-low-TER Nifty 50 large-cap core ETF (Upstox).",
        ),
    ),
}


def screen_underweight_candidates(
    snapshot: PortfolioSnapshot,
    rebalance_plan: RebalancePlan,
    *,
    market_tool: MarketDataTool | None = None,
    enrich_quotes: bool = False,
) -> ScreenerReport:
    """Match underweight target asset classes to curated low-cost EUR/INR ETFs."""
    underweight: list[str] = []
    allocation_by_class: dict[str, Decimal] = {}
    notes: list[str] = []

    for alloc in rebalance_plan.new_cash_allocations:
        cls_key = alloc.asset_class.strip().lower()
        if cls_key not in underweight:
            underweight.append(cls_key)
        allocation_by_class[cls_key] = alloc.amount_eur

    for bucket in snapshot.rebalance.buckets:
        cls_key = bucket.asset_class.strip().lower()
        if bucket.target_pct > bucket.current_pct:
            if cls_key not in underweight:
                underweight.append(cls_key)
            if cls_key not in allocation_by_class and bucket.shortfall_eur > Decimal("0"):
                allocation_by_class[cls_key] = bucket.shortfall_eur.quantize(Decimal("0.01"))

    if not underweight:
        notes.append("No underweight asset classes detected for ETF screening.")
        return ScreenerReport(underweight_classes=[], candidates=[], notes=notes)

    existing_classes = {h.asset_class.strip().lower() for h in snapshot.holdings}
    candidates: list[ScreenerCandidate] = []
    for cls_key in underweight:
        catalog_items = _CATALOG.get(cls_key, ())
        if not catalog_items:
            notes.append(f"No curated screener catalog defined for asset class '{cls_key}'.")
            continue
        if cls_key not in existing_classes:
            notes.append(
                f"Underweight class '{cls_key}' currently has 0 existing holdings; "
                "curated EUR UCITS / India NSE candidates provided."
            )
        suggested_eur = allocation_by_class.get(cls_key)
        for template in catalog_items:
            live_price: float | None = None
            day_change_pct: float | None = None
            if enrich_quotes and market_tool is not None:
                quote = market_tool.fetch_quote_and_fundamentals(template.symbol)
                if not quote.get("error"):
                    raw_price = quote.get("price")
                    raw_chg = quote.get("day_change_pct")
                    if isinstance(raw_price, (int, float)):
                        live_price = float(raw_price)
                    if isinstance(raw_chg, (int, float)):
                        day_change_pct = float(raw_chg)
            candidates.append(
                template.model_copy(
                    update={
                        "estimated_allocation_eur": suggested_eur,
                        "live_price": live_price,
                        "day_change_pct": day_change_pct,
                    }
                )
            )

    return ScreenerReport(
        underweight_classes=underweight,
        candidates=candidates,
        notes=notes,
    )


__all__ = ["screen_underweight_candidates"]
