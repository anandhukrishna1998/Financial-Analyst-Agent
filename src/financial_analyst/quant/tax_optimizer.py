"""Jurisdiction-isolated tax-loss and India FY LTCG gain harvesting engine."""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal
from typing import Literal

from financial_analyst.schemas.analysis import (
    EurTaxPlan,
    IndiaFyTaxPlan,
    TaxHarvestReport,
    TaxLotCandidate,
)
from financial_analyst.schemas.portfolio import OpenLot, PortfolioSnapshot, lookup_fx_rate

_CENT = Decimal("0.01")
_QTY_QUANT = Decimal("0.0001")
_LONG_TERM_THRESHOLD_DAYS = 365
_NEAR_LT_MIN_DAYS = 320


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _lot_term(held_days: int) -> Literal["short_term", "long_term"]:
    """Sangam classifies held_days > 365 as long-term."""
    return "long_term" if held_days > _LONG_TERM_THRESHOLD_DAYS else "short_term"


def _resolve_native_gain(lot: OpenLot, snapshot: PortfolioSnapshot) -> Decimal | None:
    """Resolve lot unrealized gain in its native currency (INR/EUR), or None if FX missing."""
    if lot.unrealized_gain_native is not None:
        return lot.unrealized_gain_native.quantize(_CENT)
    currency = lot.currency.strip().upper()
    if currency == "EUR":
        return lot.unrealized_gain_eur.quantize(_CENT)
    if not currency:
        return None
    fx_rate = lookup_fx_rate(snapshot.fx, currency)
    if fx_rate is not None and fx_rate.eur > Decimal("0"):
        return (lot.unrealized_gain_eur / fx_rate.eur).quantize(_CENT)
    return None


def _make_near_lt_candidate(
    lot: OpenLot,
    gain_native: Decimal | None,
    jurisdiction_label: str,
) -> TaxLotCandidate:
    """Create a hold_for_long_term watch entry for a profitable lot within 45d of >365d."""
    days_remaining = (_LONG_TERM_THRESHOLD_DAYS + 1) - lot.held_days
    return TaxLotCandidate(
        platform=lot.platform,
        asset=lot.asset,
        ticker=lot.ticker,
        opened=lot.opened,
        held_days=lot.held_days,
        term="short_term",
        quantity=lot.quantity,
        gain_eur=lot.unrealized_gain_eur.quantize(_CENT),
        gain_native=gain_native,
        currency=lot.currency,
        days_to_long_term=days_remaining,
        action="hold_for_long_term",
        rationale=(
            f"Profitable {jurisdiction_label} lot is {days_remaining} day(s) away from "
            "long-term status (>365 days); defer selling to avoid short-term tax treatment."
        ),
    )


def analyze_tax_opportunities(
    snapshot: PortfolioSnapshot,
    min_loss_eur: Decimal = Decimal("100"),
    min_loss_pct: float = 5.0,
) -> TaxHarvestReport:
    """Analyze tax harvesting opportunities while isolating India FY INR and EUR buckets."""
    if not min_loss_eur.is_finite() or min_loss_eur < Decimal("0"):
        raise ValueError("min_loss_eur must be a finite non-negative Decimal")
    if min_loss_pct < 0.0:
        raise ValueError("min_loss_pct must be non-negative")

    min_loss_q = min_loss_eur.quantize(_CENT)
    warnings: list[str] = []
    excluded_unreconciled_assets: list[str] = []

    for holding in snapshot.holdings:
        if holding.reconciliation_status != "ok" or holding.cost_status != "ok":
            _append_unique(excluded_unreconciled_assets, holding.asset)

    for asset in snapshot.tax.unreconciled_assets:
        _append_unique(excluded_unreconciled_assets, asset)

    if excluded_unreconciled_assets:
        warnings.append(
            "Excluded unreconciled or incomplete-cost-basis asset(s) from tax harvesting: "
            + ", ".join(excluded_unreconciled_assets)
            + "."
        )

    if not snapshot.tax.india_fy.complete:
        warnings.append("India FY realized tax ledger is marked incomplete; verify before trading.")
    if not snapshot.tax.calendar_eur.complete:
        warnings.append("EUR calendar tax ledger is marked incomplete; verify before trading.")

    unreconciled_set = set(excluded_unreconciled_assets)
    reconciled_lots = [lot for lot in snapshot.open_lots if lot.asset not in unreconciled_set]

    # Strict jurisdiction isolation: Upstox (India FY INR) vs IBKR/Binance (EUR).
    india_lots = [lot for lot in reconciled_lots if lot.platform.strip().lower() == "upstox"]
    eur_lots = [lot for lot in reconciled_lots if lot.platform.strip().lower() != "upstox"]

    # --- India FY (INR) bucket ---
    india_summary = snapshot.tax.india_fy
    headroom_inr = india_summary.ltcg_remaining_headroom_inr.quantize(_CENT)
    india_notes: list[str] = [
        "India FY (INR) lots are strictly isolated from IBKR/Binance EUR tax lots; "
        "no cross-jurisdiction loss offsetting is applied."
    ]

    india_lt_gain_pool: list[tuple[OpenLot, Decimal]] = []
    india_losses: list[TaxLotCandidate] = []
    india_watch: list[TaxLotCandidate] = []

    for lot in india_lots:
        term = _lot_term(lot.held_days)
        gain_eur = lot.unrealized_gain_eur.quantize(_CENT)
        gain_inr = _resolve_native_gain(lot, snapshot)
        if gain_inr is None:
            ccy_label = lot.currency.strip().upper() or "INR"
            _append_unique(
                india_notes,
                f"Skipped India FY lot {lot.asset} ({lot.opened}): "
                f"native INR unrealized gain and {ccy_label} FX rate unavailable.",
            )
            _append_unique(
                warnings,
                f"Skipped Upstox lot {lot.asset} ({lot.opened}): "
                f"native INR cost/gain and {ccy_label} FX rate unavailable.",
            )
            continue

        inr_fx = lookup_fx_rate(snapshot.fx, "INR")
        min_loss_inr = (
            (min_loss_q / inr_fx.eur).quantize(_CENT)
            if inr_fx is not None and inr_fx.eur > Decimal("0")
            else None
        )
        loss_pct_native = (
            float(gain_inr / lot.cost_native * Decimal("100"))
            if lot.cost_native is not None and lot.cost_native > Decimal("0")
            else 0.0
        )
        meets_india_loss = gain_inr < Decimal("0") and (
            (min_loss_inr is not None and gain_inr <= -min_loss_inr)
            or (min_loss_inr is None and gain_eur <= -min_loss_q)
            or loss_pct_native <= -min_loss_pct
        )

        # India FY tax status depends strictly on native INR gains/losses, never EUR FX sign.
        if (
            _NEAR_LT_MIN_DAYS <= lot.held_days <= _LONG_TERM_THRESHOLD_DAYS
            and gain_inr > Decimal("0")
        ):
            india_watch.append(_make_near_lt_candidate(lot, gain_inr, "India FY"))
        elif term == "long_term" and gain_inr > Decimal("0"):
            india_lt_gain_pool.append((lot, gain_inr))
        elif meets_india_loss:
            india_losses.append(
                TaxLotCandidate(
                    platform=lot.platform,
                    asset=lot.asset,
                    ticker=lot.ticker,
                    opened=lot.opened,
                    held_days=lot.held_days,
                    term=term,
                    quantity=lot.quantity,
                    gain_eur=gain_eur,
                    gain_native=gain_inr,
                    currency=lot.currency,
                    days_to_long_term=None,
                    action="harvest_loss",
                    rationale=(
                        f"Unrealized {term.replace('_', '-')} loss of EUR {abs(gain_eur)} "
                        f"(INR {abs(gain_inr)}) in India FY bucket; "
                        "usable only against India gains."
                    ),
                )
            )

    india_gain_candidates: list[TaxLotCandidate] = []
    if headroom_inr <= Decimal("0"):
        india_notes.append(
            f"India FY {india_summary.fy_label} LTCG exemption headroom is {headroom_inr} INR; "
            "no gain-harvesting trades emitted."
        )
    else:
        remaining_budget = headroom_inr
        india_lt_gain_pool.sort(
            key=lambda item: (-item[1], -item[0].held_days, item[0].asset, item[0].opened)
        )
        for lot, gain_inr in india_lt_gain_pool:
            if remaining_budget <= Decimal("0"):
                break
            if gain_inr <= remaining_budget:
                india_gain_candidates.append(
                    TaxLotCandidate(
                        platform=lot.platform,
                        asset=lot.asset,
                        ticker=lot.ticker,
                        opened=lot.opened,
                        held_days=lot.held_days,
                        term="long_term",
                        quantity=lot.quantity,
                        gain_eur=lot.unrealized_gain_eur.quantize(_CENT),
                        gain_native=gain_inr,
                        currency=lot.currency,
                        days_to_long_term=None,
                        action="harvest_gain",
                        rationale=(
                            f"Harvest INR {gain_inr} LTCG within remaining "
                            f"India FY {india_summary.fy_label} exemption headroom."
                        ),
                    )
                )
                remaining_budget = (remaining_budget - gain_inr).quantize(_CENT)
            elif lot.quantity > Decimal("0"):
                ratio = remaining_budget / gain_inr
                harvest_qty = (lot.quantity * ratio).quantize(_QTY_QUANT, rounding=ROUND_DOWN)
                if harvest_qty <= Decimal("0"):
                    continue
                actual_ratio = harvest_qty / lot.quantity
                harvest_inr = (gain_inr * actual_ratio).quantize(_CENT, rounding=ROUND_DOWN)
                harvest_eur = (lot.unrealized_gain_eur * actual_ratio).quantize(
                    _CENT, rounding=ROUND_DOWN
                )
                if harvest_inr <= Decimal("0"):
                    continue
                india_gain_candidates.append(
                    TaxLotCandidate(
                        platform=lot.platform,
                        asset=lot.asset,
                        ticker=lot.ticker,
                        opened=lot.opened,
                        held_days=lot.held_days,
                        term="long_term",
                        quantity=harvest_qty,
                        gain_eur=harvest_eur,
                        gain_native=harvest_inr,
                        currency=lot.currency,
                        days_to_long_term=None,
                        action="harvest_gain",
                        rationale=(
                            f"Partial lot harvest ({harvest_qty} of {lot.quantity} units) "
                            f"for INR {harvest_inr} LTCG to stay within remaining headroom."
                        ),
                    )
                )
                remaining_budget = (remaining_budget - harvest_inr).quantize(_CENT)
                break

    estimated_harvestable_ltcg_inr = sum(
        ((c.gain_native or Decimal("0.00")) for c in india_gain_candidates),
        Decimal("0.00"),
    ).quantize(_CENT)

    india_losses.sort(key=lambda c: (c.gain_eur, c.asset, c.opened))
    india_watch.sort(key=lambda c: (c.days_to_long_term or 999, -c.gain_eur, c.asset))

    india_plan = IndiaFyTaxPlan(
        fy_label=india_summary.fy_label,
        ltcg_exemption_inr=india_summary.ltcg_exemption_inr.quantize(_CENT),
        ltcg_remaining_headroom_inr=headroom_inr,
        gain_harvest_candidates=india_gain_candidates,
        loss_harvest_candidates=india_losses,
        near_long_term_watch=india_watch,
        estimated_harvestable_ltcg_inr=estimated_harvestable_ltcg_inr,
        notes=india_notes,
    )

    # --- EUR bucket (IBKR / Binance) ---
    eur_losses: list[TaxLotCandidate] = []
    eur_watch: list[TaxLotCandidate] = []
    eur_notes: list[str] = [
        "EUR bucket covers non-Upstox platforms (IBKR/Binance) only and never offsets India FY INR."
    ]

    for lot in eur_lots:
        term = _lot_term(lot.held_days)
        gain_eur = lot.unrealized_gain_eur.quantize(_CENT)
        gain_native = _resolve_native_gain(lot, snapshot)

        eur_loss_pct = (
            float(gain_eur / lot.cost_eur * Decimal("100"))
            if lot.cost_eur > Decimal("0")
            else 0.0
        )
        meets_eur_loss = gain_eur < Decimal("0") and (
            gain_eur <= -min_loss_q or eur_loss_pct <= -min_loss_pct
        )
        if (
            _NEAR_LT_MIN_DAYS <= lot.held_days <= _LONG_TERM_THRESHOLD_DAYS
            and gain_eur > Decimal("0")
        ):
            eur_watch.append(_make_near_lt_candidate(lot, gain_native, "EUR"))
        elif meets_eur_loss:
            eur_losses.append(
                TaxLotCandidate(
                    platform=lot.platform,
                    asset=lot.asset,
                    ticker=lot.ticker,
                    opened=lot.opened,
                    held_days=lot.held_days,
                    term=term,
                    quantity=lot.quantity,
                    gain_eur=gain_eur,
                    gain_native=gain_native,
                    currency=lot.currency,
                    days_to_long_term=None,
                    action="harvest_loss",
                    rationale=(
                        f"Harvest EUR {abs(gain_eur)} {term.replace('_', '-')} loss "
                        f"on {lot.platform} to offset realized EUR gains."
                    ),
                )
            )

    eur_losses.sort(key=lambda c: (c.gain_eur, c.asset, c.opened))
    eur_watch.sort(key=lambda c: (c.days_to_long_term or 999, -c.gain_eur, c.asset))
    total_harvestable_loss_eur = sum(
        (abs(c.gain_eur) for c in eur_losses),
        Decimal("0.00"),
    ).quantize(_CENT)

    eur_plan = EurTaxPlan(
        loss_harvest_candidates=eur_losses,
        near_long_term_watch=eur_watch,
        total_harvestable_loss_eur=total_harvestable_loss_eur,
        notes=eur_notes,
    )

    return TaxHarvestReport(
        as_of=snapshot.as_of,
        india_fy=india_plan,
        eur_bucket=eur_plan,
        excluded_unreconciled_assets=excluded_unreconciled_assets,
        warnings=warnings,
    )


__all__ = ["analyze_tax_opportunities"]
