"""Deterministic portfolio rebalancing planner with exact cent allocation."""

from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from financial_analyst.schemas.analysis import (
    NewCashAllocation,
    RebalancePlan,
    RebalanceTrade,
)
from financial_analyst.schemas.portfolio import Holding, PortfolioSnapshot

_CENT = Decimal("0.01")


def _allocate_exact_cents(
    total_eur: Decimal,
    weights: list[tuple[str, Decimal]],
) -> dict[str, Decimal]:
    """Distribute ``total_eur`` proportionally using ROUND_DOWN + remainder to largest share."""
    positive_weights = [(name, w) for name, w in weights if w > Decimal("0")]
    if total_eur <= Decimal("0") or not positive_weights:
        return {name: Decimal("0.00") for name, _ in weights}

    total_weight = sum((w for _, w in positive_weights), Decimal("0"))
    raw_shares: dict[str, Decimal] = {}
    floored: dict[str, Decimal] = {}
    for name, weight in positive_weights:
        raw = (total_eur * weight) / total_weight
        raw_shares[name] = raw
        floored[name] = raw.quantize(_CENT, rounding=ROUND_DOWN)

    remainder = (total_eur - sum(floored.values(), Decimal("0.00"))).quantize(_CENT)
    if remainder != Decimal("0.00"):
        largest_name = max(
            (name for name, _ in positive_weights),
            key=lambda name: (raw_shares[name], name),
        )
        floored[largest_name] = (floored[largest_name] + remainder).quantize(_CENT)

    return floored


def _candidate_assets_by_class(holdings: list[Holding]) -> dict[str, list[str]]:
    """Group holding asset names by normalized asset_class, largest EUR value first."""
    grouped: dict[str, list[Holding]] = {}
    for holding in holdings:
        key = holding.asset_class.strip().lower()
        grouped.setdefault(key, []).append(holding)

    return {
        key: [h.asset for h in sorted(items, key=lambda h: (-h.value_eur, h.asset))]
        for key, items in grouped.items()
    }


def _build_sell_tax_note(holdings: list[Holding], asset_class: str) -> str:
    """Summarize tax considerations for selling an overweight asset class."""
    cls_holdings = [h for h in holdings if h.asset_class.strip().lower() == asset_class.lower()]
    reconciled_holdings = [
        h for h in cls_holdings if h.reconciliation_status == "ok" and h.cost_status == "ok"
    ]
    has_incomplete = len(reconciled_holdings) < len(cls_holdings)
    has_inr = any(
        h.currency.upper() == "INR" or h.platform_code.lower() == "upstox"
        for h in cls_holdings
    )
    has_gain = any(
        h.gain_eur is not None and h.gain_eur > Decimal("0") for h in reconciled_holdings
    )
    has_loss = any(
        h.gain_eur is not None and h.gain_eur < Decimal("0") for h in reconciled_holdings
    )

    parts: list[str] = ["Selling realizes capital gains/losses."]
    if has_inr:
        parts.append("Includes India FY (INR) assets; keep India FY tax bucket separate from EUR.")
    if has_gain and has_loss:
        parts.append("Prefer tax-loss or LTCG-headroom lots via the tax optimizer.")
    elif has_gain:
        parts.append("Check holding periods (>365d LT vs ST) and LTCG headroom before trimming.")
    elif has_loss:
        parts.append(
            "Consider harvesting loss lots to offset realized gains in the same jurisdiction."
        )
    if has_incomplete:
        parts.append(
            "Some holdings have incomplete cost basis or unreconciled history; "
            "verify tax lots before realizing gains/losses."
        )
    return " ".join(parts)


def build_rebalance_plan(
    snapshot: PortfolioSnapshot,
    add_eur: Decimal = Decimal("0"),
) -> RebalancePlan:
    """Compute zero-sell new-cash allocations and a net-zero full rebalance schedule."""
    if not add_eur.is_finite() or add_eur < Decimal("0"):
        raise ValueError("add_eur must be a finite non-negative Decimal")

    add_q = add_eur.quantize(_CENT, rounding=ROUND_HALF_UP)
    rebalance = snapshot.rebalance
    buckets = rebalance.buckets

    bucket_current_eur = {
        b.asset_class: b.current_eur.quantize(_CENT, rounding=ROUND_HALF_UP)
        for b in buckets
    }
    bucket_sum = sum(bucket_current_eur.values(), Decimal("0.00")).quantize(_CENT)
    total_portfolio_eur = (
        rebalance.total_eur
        if rebalance.total_eur > Decimal("0")
        else (bucket_sum if bucket_sum > Decimal("0") else snapshot.overview.total_eur)
    ).quantize(_CENT)

    if not rebalance.targets_set or not buckets:
        return RebalancePlan(
            targets_set=False,
            total_portfolio_eur=total_portfolio_eur,
            add_eur=add_q,
            max_drift_pct=0.0,
            new_cash_allocations=[],
            full_rebalance_trades=[],
            notes=[
                "Target asset-class allocations are not configured; rebalance schedule unavailable."
            ],
        )

    notes: list[str] = []
    candidates_map = _candidate_assets_by_class(snapshot.holdings)
    max_drift_pct = max(abs(float(b.current_pct) - float(b.target_pct)) for b in buckets)

    target_weights = [
        (b.asset_class, Decimal(str(b.target_pct)))
        for b in buckets
        if b.target_pct > 0.0
    ]
    target_pct_sum = sum((w for _, w in target_weights), Decimal("0"))

    if target_pct_sum <= Decimal("0"):
        return RebalancePlan(
            targets_set=False,
            total_portfolio_eur=total_portfolio_eur,
            add_eur=add_q,
            max_drift_pct=max_drift_pct,
            new_cash_allocations=[],
            full_rebalance_trades=[],
            notes=["Target allocation percentages sum to zero; cannot compute rebalance trades."],
        )

    if abs(target_pct_sum - Decimal("100")) > Decimal("0.05"):
        notes.append(
            f"Target weights sum to {target_pct_sum}%; normalized proportionally to 100%."
        )

    # 1. Zero-sell new-cash allocation toward underweight classes.
    new_cash_allocations: list[NewCashAllocation] = []
    if add_q > Decimal("0"):
        post_total = bucket_sum + add_q
        underweight_needs: list[tuple[str, Decimal]] = []
        for bucket in buckets:
            if bucket.target_pct <= 0.0:
                continue
            target_after = (post_total * Decimal(str(bucket.target_pct))) / target_pct_sum
            need = target_after - bucket_current_eur[bucket.asset_class]
            if need > Decimal("0"):
                underweight_needs.append((bucket.asset_class, need))

        allocation_weights = underweight_needs if underweight_needs else target_weights
        allocated_map = _allocate_exact_cents(add_q, allocation_weights)
        for asset_class, amount in sorted(
            allocated_map.items(),
            key=lambda item: (-item[1], item[0]),
        ):
            if amount <= Decimal("0"):
                continue
            cls_candidates = candidates_map.get(asset_class.strip().lower(), [])
            if not cls_candidates:
                notes.append(
                    f"No existing holdings in underweight class '{asset_class}'; "
                    "select a new instrument."
                )
            new_cash_allocations.append(
                NewCashAllocation(
                    asset_class=asset_class,
                    amount_eur=amount,
                    candidate_assets=cls_candidates,
                )
            )

    # 2. Full rebalance buy/sell schedule (net-zero across bucket total).
    full_rebalance_trades: list[RebalanceTrade] = []
    if bucket_sum > Decimal("0"):
        target_eur_map = _allocate_exact_cents(bucket_sum, target_weights)
        for bucket in buckets:
            target_eur = target_eur_map.get(bucket.asset_class, Decimal("0.00"))
            delta = (target_eur - bucket_current_eur[bucket.asset_class]).quantize(_CENT)
            if delta == Decimal("0.00"):
                continue

            action = "buy" if delta > Decimal("0") else "sell"
            cls_candidates = candidates_map.get(bucket.asset_class.strip().lower(), [])
            tax_note = (
                _build_sell_tax_note(snapshot.holdings, bucket.asset_class)
                if action == "sell"
                else None
            )
            full_rebalance_trades.append(
                RebalanceTrade(
                    asset_class=bucket.asset_class,
                    action=action,
                    amount_eur=abs(delta),
                    current_pct=float(bucket.current_pct),
                    target_pct=float(bucket.target_pct),
                    gap_pct=round(float(bucket.current_pct) - float(bucket.target_pct), 4),
                    candidate_assets=cls_candidates,
                    tax_note=tax_note,
                )
            )

        full_rebalance_trades.sort(
            key=lambda trade: (
                0 if trade.action == "sell" else 1,
                -trade.amount_eur,
                trade.asset_class,
            )
        )
    else:
        notes.append("Current portfolio bucket total is EUR 0.00; no sell/buy trades generated.")

    return RebalancePlan(
        targets_set=True,
        total_portfolio_eur=total_portfolio_eur,
        add_eur=add_q,
        max_drift_pct=max_drift_pct,
        new_cash_allocations=new_cash_allocations,
        full_rebalance_trades=full_rebalance_trades,
        notes=notes,
    )


__all__ = ["build_rebalance_plan"]
