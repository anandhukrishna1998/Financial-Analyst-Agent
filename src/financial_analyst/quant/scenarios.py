"""Deterministic what-if reallocation and market/FX stress-test engine."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal

from financial_analyst.quant.rebalance import build_rebalance_plan
from financial_analyst.quant.risk import analyze_risk
from financial_analyst.schemas.analysis import ScenarioResult, ScenarioShock
from financial_analyst.schemas.portfolio import PortfolioSnapshot

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

DEFAULT_STRESS_SCENARIOS: tuple[ScenarioShock, ...] = (
    ScenarioShock(
        name="Equity Crash (-20%)",
        description="Global equity -20%, crypto -25%, gold +5% defensive flight.",
        equity_shock_pct=-20.0,
        crypto_shock_pct=-25.0,
        gold_shock_pct=5.0,
    ),
    ScenarioShock(
        name="Crypto Winter (-45%)",
        description="Crypto drawdown of -45% with equities and gold unchanged.",
        crypto_shock_pct=-45.0,
    ),
    ScenarioShock(
        name="INR Depreciation (-10% vs EUR)",
        description="10% INR depreciation against EUR impacting Upstox/INR holdings.",
        fx_shocks_pct={"INR": -10.0},
    ),
    ScenarioShock(
        name="Stagflation Shock",
        description="Equities -15%, fixed income/debt -5%, gold +10%.",
        equity_shock_pct=-15.0,
        debt_shock_pct=-5.0,
        gold_shock_pct=10.0,
    ),
)

_REALLOCATE_RE = re.compile(
    r"\b(?:sell|shift|move|reallocate)\s+(\d+(?:\.\d+)?)\s*%\s*(?:of\s+)?([A-Za-z0-9_.-]+)"
    r"\s+(?:into|to)\s+([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
_CLASS_SHOCK_RE = re.compile(
    r"\b(equit(?:y|ies)|stocks?|crypto|gold|debt|bonds?|inr|usd)\s+"
    r"(?:drop|drops|fall|falls|crash|crashes|down|decline|declines|rise|rises|up|gain|gains)"
    r"\s*(?:by\s*)?([+-]?\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)


def _multiplier_from_pct(pct: float) -> Decimal:
    factor = Decimal("1") + (Decimal(str(pct)) / Decimal("100"))
    return max(Decimal("0"), factor)


def _compute_hhi_and_top_pct(asset_values: dict[str, Decimal]) -> tuple[float, float]:
    total = sum((v for v in asset_values.values() if v > _ZERO), _ZERO)
    if total <= _ZERO:
        return 0.0, 0.0
    weights = [float(v / total) for v in asset_values.values() if v > _ZERO]
    hhi = round(sum(w * w for w in weights), 6)
    top_pct = round(max(weights) * 100.0, 2) if weights else 0.0
    return hhi, top_pct


def _compute_max_drift_pct(
    snapshot: PortfolioSnapshot,
    class_totals: dict[str, Decimal],
) -> float:
    rebalance = snapshot.rebalance
    if not rebalance.targets_set or not rebalance.buckets:
        return 0.0
    total = sum(class_totals.values(), _ZERO)
    if total <= _ZERO:
        return 0.0
    max_drift = 0.0
    for bucket in rebalance.buckets:
        cls_key = bucket.asset_class.strip().lower()
        cls_val = class_totals.get(cls_key, _ZERO)
        cur_pct = float(cls_val / total * Decimal("100"))
        drift = abs(cur_pct - float(bucket.target_pct))
        if drift > max_drift:
            max_drift = drift
    return round(max_drift, 2)


def run_stress_scenario(
    snapshot: PortfolioSnapshot,
    shock: ScenarioShock,
) -> ScenarioResult:
    """Compute exact before/after EUR impact of a market, FX, or reallocation scenario."""
    baseline_risk = analyze_risk(snapshot)
    baseline_rebalance = build_rebalance_plan(snapshot)

    class_shock_map: dict[str, float] = {
        "equity": shock.equity_shock_pct,
        "crypto": shock.crypto_shock_pct,
        "gold": shock.gold_shock_pct,
        "debt": shock.debt_shock_pct,
    }
    fx_shock_upper = {k.strip().upper(): v for k, v in shock.fx_shocks_pct.items()}
    asset_shock_upper = {k.strip().upper(): v for k, v in shock.asset_shocks_pct.items()}

    baseline_holdings_total = sum(
        (h.value_eur for h in snapshot.holdings), _ZERO
    ).quantize(_CENT)
    cash_eur = snapshot.overview.cash_eur.quantize(_CENT)
    baseline_total = (
        snapshot.overview.total_eur
        if snapshot.overview.total_eur > _ZERO
        else (baseline_holdings_total + cash_eur)
    ).quantize(_CENT)

    stressed_by_asset: dict[str, Decimal] = {}
    asset_to_class: dict[str, str] = {}
    holding_meta_by_asset: dict[str, tuple[str, str, str]] = {}

    for h in snapshot.holdings:
        cls_key = h.asset_class.strip().lower()
        ccy_key = h.currency.strip().upper()
        asset_key = h.asset.strip()
        ticker_key = h.ticker.strip()

        cls_mult = _multiplier_from_pct(class_shock_map.get(cls_key, 0.0))
        fx_mult = _multiplier_from_pct(fx_shock_upper.get(ccy_key, 0.0))
        specific_shock = asset_shock_upper.get(
            asset_key.upper(),
            asset_shock_upper.get(ticker_key.upper(), 0.0),
        )
        asset_mult = _multiplier_from_pct(specific_shock)

        stressed_val = (h.value_eur * cls_mult * fx_mult * asset_mult).quantize(
            _CENT, rounding=ROUND_HALF_UP
        )
        stressed_by_asset[asset_key] = stressed_by_asset.get(asset_key, _ZERO) + stressed_val
        asset_to_class[asset_key] = cls_key
        holding_meta_by_asset[asset_key] = (h.platform_code, h.reconciliation_status, h.cost_status)

    realized_tax_note: str | None = None
    if shock.reallocate_from and shock.reallocate_to and shock.reallocate_pct > 0.0:
        src_query = shock.reallocate_from.strip().upper()
        dst_query = shock.reallocate_to.strip()
        matched_src = next(
            (name for name in stressed_by_asset if name.upper() == src_query),
            None,
        )
        if matched_src is not None and stressed_by_asset[matched_src] > _ZERO:
            fraction = min(Decimal("1"), Decimal(str(shock.reallocate_pct)) / Decimal("100"))
            moved_eur = (stressed_by_asset[matched_src] * fraction).quantize(
                _CENT, rounding=ROUND_HALF_UP
            )
            stressed_by_asset[matched_src] = (
                stressed_by_asset[matched_src] - moved_eur
            ).quantize(_CENT)

            # Match destination either by existing asset or by target asset class name.
            matched_dst = next(
                (name for name in stressed_by_asset if name.upper() == dst_query.upper()),
                None,
            )
            known_classes = {b.asset_class.strip().lower() for b in snapshot.rebalance.buckets} | {
                "equity",
                "debt",
                "gold",
                "crypto",
                "cash",
            }
            if matched_dst is not None:
                stressed_by_asset[matched_dst] = (
                    stressed_by_asset[matched_dst] + moved_eur
                ).quantize(_CENT)
            elif dst_query.lower() in known_classes:
                synthetic_name = f"NEW_{dst_query.upper()}"
                stressed_by_asset[synthetic_name] = (
                    stressed_by_asset.get(synthetic_name, _ZERO) + moved_eur
                ).quantize(_CENT)
                asset_to_class[synthetic_name] = dst_query.lower()
            else:
                dst_upper = dst_query.upper()
                stressed_by_asset[dst_upper] = (
                    stressed_by_asset.get(dst_upper, _ZERO) + moved_eur
                ).quantize(_CENT)
                asset_to_class[dst_upper] = "equity"

            plat_code, recon_status, cost_status = holding_meta_by_asset[matched_src]
            jurisdiction = (
                "India FY (INR)" if plat_code.strip().lower() == "upstox" else "EUR bucket"
            )
            note_parts = [
                f"Reallocating {shock.reallocate_pct:.1f}% of {matched_src} "
                f"({moved_eur:.2f} EUR) triggers taxable realization in {jurisdiction}."
            ]
            if recon_status != "ok" or cost_status != "ok":
                note_parts.append(
                    "Cost basis or reconciliation for source holding is incomplete; verify lots."
                )
            realized_tax_note = " ".join(note_parts)

    stressed_cash = cash_eur
    if fx_shock_upper.get("EUR", 0.0) != 0.0:
        stressed_cash = (cash_eur * _multiplier_from_pct(fx_shock_upper["EUR"])).quantize(_CENT)

    stressed_holdings_total = sum(stressed_by_asset.values(), _ZERO).quantize(_CENT)
    stressed_total = (stressed_holdings_total + stressed_cash).quantize(_CENT)
    delta_eur = (stressed_total - baseline_total).quantize(_CENT)
    delta_pct = (
        round(float(delta_eur / baseline_total * Decimal("100")), 2)
        if baseline_total > _ZERO
        else 0.0
    )

    stressed_hhi, stressed_top_pct = _compute_hhi_and_top_pct(stressed_by_asset)

    class_totals: dict[str, Decimal] = {}
    for asset_name, val in stressed_by_asset.items():
        cls_key = asset_to_class.get(asset_name, "equity")
        class_totals[cls_key] = class_totals.get(cls_key, _ZERO) + val
    stressed_drift = _compute_max_drift_pct(snapshot, class_totals)

    return ScenarioResult(
        scenario_name=shock.name,
        description=shock.description,
        baseline_total_eur=baseline_total,
        stressed_total_eur=stressed_total,
        delta_eur=delta_eur,
        delta_pct=delta_pct,
        baseline_hhi=round(baseline_risk.hhi, 6),
        stressed_hhi=stressed_hhi,
        baseline_top_holding_pct=round(baseline_risk.top_holding_weight_pct, 2),
        stressed_top_holding_pct=stressed_top_pct,
        baseline_max_drift_pct=round(baseline_rebalance.max_drift_pct, 2),
        stressed_max_drift_pct=stressed_drift,
        realized_tax_note=realized_tax_note,
    )


def run_stress_suite(
    snapshot: PortfolioSnapshot,
    custom_shocks: Sequence[ScenarioShock] | None = None,
) -> list[ScenarioResult]:
    """Evaluate default stress suite plus any caller-supplied what-if scenarios."""
    shocks: list[ScenarioShock] = list(DEFAULT_STRESS_SCENARIOS)
    if custom_shocks:
        shocks.extend(custom_shocks)
    return [run_stress_scenario(snapshot, shock) for shock in shocks]


def parse_what_if_question(
    question: str,
    snapshot: PortfolioSnapshot,
) -> ScenarioShock | None:
    """Parse common what-if phrasing into a deterministic ``ScenarioShock`` if present."""
    q = question.strip()
    if not q:
        return None

    realloc_match = _REALLOCATE_RE.search(q)
    if realloc_match:
        pct = min(100.0, max(0.0, float(realloc_match.group(1))))
        src = realloc_match.group(2)
        dst = realloc_match.group(3)
        known_assets = {h.asset.upper() for h in snapshot.holdings}
        if src.upper() in known_assets:
            return ScenarioShock(
                name=f"What-If: {pct:.0f}% {src.upper()} -> {dst.upper()}",
                description=f"Shift {pct:.0f}% of {src.upper()} into {dst.upper()}.",
                reallocate_from=src,
                reallocate_to=dst,
                reallocate_pct=pct,
            )

    shock_kwargs: dict[str, float] = {}
    fx_shocks: dict[str, float] = {}
    for match in _CLASS_SHOCK_RE.finditer(q):
        target = match.group(1).lower()
        raw_num = float(match.group(2))
        verb_slice = match.group(0).lower()
        is_drop = any(w in verb_slice for w in ("drop", "fall", "crash", "down", "decline"))
        signed_pct = -abs(raw_num) if is_drop else raw_num
        if target.startswith("equit") or target.startswith("stock"):
            shock_kwargs["equity_shock_pct"] = signed_pct
        elif target == "crypto":
            shock_kwargs["crypto_shock_pct"] = signed_pct
        elif target == "gold":
            shock_kwargs["gold_shock_pct"] = signed_pct
        elif target.startswith("debt") or target.startswith("bond"):
            shock_kwargs["debt_shock_pct"] = signed_pct
        elif target in {"inr", "usd"}:
            fx_shocks[target.upper()] = signed_pct

    if shock_kwargs or fx_shocks:
        return ScenarioShock(
            name="Custom Question What-If",
            description="Parsed scenario shock from user question.",
            fx_shocks_pct=fx_shocks,
            **shock_kwargs,
        )
    return None


__all__ = [
    "DEFAULT_STRESS_SCENARIOS",
    "parse_what_if_question",
    "run_stress_scenario",
    "run_stress_suite",
]
