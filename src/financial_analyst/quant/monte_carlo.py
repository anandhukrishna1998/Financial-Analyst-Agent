"""Vectorized numpy GBM Monte Carlo simulator for FIRE and savings goals."""

from __future__ import annotations

import math
from datetime import date
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal

import numpy as np
from numpy.typing import NDArray

from financial_analyst.quant.risk import analyze_risk
from financial_analyst.schemas.analysis import MonteCarloResult
from financial_analyst.schemas.portfolio import GoalItem, PortfolioSnapshot

_CENT = Decimal("0.01")
_DEFAULT_VOLATILITY_PCT = 15.0
_FALLBACK_HORIZON_YEARS: tuple[int, ...] = (10, 20, 30)
_TARGET_CONFIDENCE_PCT = 80.0


def _parse_as_of_date(as_of: str | None) -> date:
    """Parse ISO date prefix from snapshot.as_of, falling back to today."""
    if as_of:
        try:
            return date.fromisoformat(as_of[:10])
        except ValueError:
            pass
    return date.today()


def _resolve_horizons_for_goal(as_of_date: date, goal: GoalItem) -> list[tuple[str, int]]:
    """Return [(label, horizon_months)] using target_date or 10/20/30y fallback horizons."""
    if goal.target_date:
        try:
            target_dt = date.fromisoformat(goal.target_date[:10])
        except ValueError:
            pass
        else:
            months = (target_dt.year - as_of_date.year) * 12 + (
                target_dt.month - as_of_date.month
            )
            if target_dt.day > as_of_date.day:
                months += 1
            return [(goal.name, max(1, months))]

    return [(f"{goal.name} ({years}y)", years * 12) for years in _FALLBACK_HORIZON_YEARS]


def _resolve_target_eur(goal: GoalItem) -> Decimal:
    """Resolve goal target EUR, deriving FIRE corpus from expenses/withdrawal rate if needed."""
    if goal.target_eur > Decimal("0"):
        return goal.target_eur.quantize(_CENT, rounding=ROUND_HALF_UP)
    if (
        goal.kind == "fire"
        and goal.annual_expenses_eur is not None
        and goal.withdrawal_rate_pct is not None
        and goal.withdrawal_rate_pct > 0.0
    ):
        rate = Decimal(str(goal.withdrawal_rate_pct)) / Decimal("100")
        corpus = goal.annual_expenses_eur / rate
        return corpus.quantize(_CENT, rounding=ROUND_HALF_UP)
    return Decimal("0.00")


def _simulate_paths(
    initial_eur: float,
    monthly_contribution: float,
    target_eur: float,
    growth_factors: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Run vectorized monthly GBM compounding with end-of-month contributions."""
    paths, horizon_months = growth_factors.shape
    wealth = np.full(paths, initial_eur, dtype=np.float64)
    sentinel = horizon_months + 1
    first_reach = np.full(paths, sentinel, dtype=np.int64)

    if initial_eur >= target_eur:
        first_reach.fill(0)

    for month_idx in range(horizon_months):
        wealth = wealth * growth_factors[:, month_idx] + monthly_contribution
        reached_now = (wealth >= target_eur) & (first_reach == sentinel)
        if np.any(reached_now):
            first_reach[reached_now] = month_idx + 1

    return wealth, first_reach


def _terminal_success_probability(
    initial_eur: float,
    monthly_contribution: float,
    target_eur: float,
    growth_factors: NDArray[np.float64],
) -> float:
    """Compute percentage of paths whose terminal wealth reaches target_eur."""
    paths, horizon_months = growth_factors.shape
    wealth = np.full(paths, initial_eur, dtype=np.float64)
    for month_idx in range(horizon_months):
        wealth = wealth * growth_factors[:, month_idx] + monthly_contribution
    return float(np.mean(wealth >= target_eur) * 100.0)


def _solve_required_monthly_contribution(
    initial_eur: float,
    target_eur: float,
    growth_factors: NDArray[np.float64],
) -> Decimal:
    """Binary-search minimum monthly EUR contribution achieving >= 80% success probability."""
    if target_eur <= 0.0:
        return Decimal("0.00")
    if (
        _terminal_success_probability(initial_eur, 0.0, target_eur, growth_factors)
        >= _TARGET_CONFIDENCE_PCT
    ):
        return Decimal("0.00")

    horizon_months = growth_factors.shape[1]
    low = 0.0
    gap = max(0.0, target_eur - initial_eur)
    high = max(100.0, (gap / max(1, horizon_months)) * 2.0)

    max_high = max(1e12, gap * 2.0)
    while (
        _terminal_success_probability(initial_eur, high, target_eur, growth_factors)
        < _TARGET_CONFIDENCE_PCT
        and high < max_high
    ):
        high *= 2.0

    if (
        _terminal_success_probability(initial_eur, high, target_eur, growth_factors)
        < _TARGET_CONFIDENCE_PCT
    ):
        return Decimal(f"{high:.2f}")

    for _ in range(45):
        mid = 0.5 * (low + high)
        if (
            _terminal_success_probability(initial_eur, mid, target_eur, growth_factors)
            >= _TARGET_CONFIDENCE_PCT
        ):
            high = mid
        else:
            low = mid

    required = Decimal(str(high)).quantize(_CENT, rounding=ROUND_CEILING)
    for _ in range(100):
        if (
            _terminal_success_probability(initial_eur, float(required), target_eur, growth_factors)
            >= _TARGET_CONFIDENCE_PCT
        ):
            break
        required = (required + _CENT).quantize(_CENT)
    return required


def simulate_goals(
    snapshot: PortfolioSnapshot,
    annual_volatility: float | None = None,
    paths: int = 2000,
    seed: int | None = None,
) -> list[MonteCarloResult]:
    """Simulate each portfolio goal via vectorized GBM Monte Carlo.

    Args:
        snapshot: Canonical portfolio snapshot containing goals and valuation history.
        annual_volatility: Annualized volatility in percentage points (e.g. ``15.0`` for 15%).
            When ``None``, uses portfolio realized volatility from ``analyze_risk`` with a 15.0%
            fallback if history is insufficient.
        paths: Number of Monte Carlo simulation paths per goal.
        seed: Optional integer PRNG seed for deterministic reproducibility.
    """
    if paths < 1:
        raise ValueError("paths must be >= 1")

    if annual_volatility is not None:
        if not math.isfinite(annual_volatility) or annual_volatility < 0.0:
            raise ValueError("annual_volatility must be a finite non-negative percentage")
        if not snapshot.goals:
            return []
        vol_pct = float(annual_volatility)
    else:
        if not snapshot.goals:
            return []
        risk = analyze_risk(snapshot)
        if (
            risk.annualized_volatility_pct is not None
            and math.isfinite(risk.annualized_volatility_pct)
            and risk.annualized_volatility_pct > 0.0
        ):
            vol_pct = float(risk.annualized_volatility_pct)
        else:
            vol_pct = _DEFAULT_VOLATILITY_PCT

    as_of_date = _parse_as_of_date(snapshot.as_of)
    sigma = vol_pct / 100.0
    dt = 1.0 / 12.0
    vol_step = sigma * math.sqrt(dt)

    results: list[MonteCarloResult] = []
    run_counter = 0
    for goal in snapshot.goals:
        current_eur = (
            goal.current_eur if goal.current_eur is not None else snapshot.overview.total_eur
        ).quantize(_CENT, rounding=ROUND_HALF_UP)
        target_eur = _resolve_target_eur(goal)
        monthly_contrib = goal.monthly_contribution_eur.quantize(_CENT, rounding=ROUND_HALF_UP)

        mu_annual = float(goal.expected_return_pct) / 100.0
        mu_cont = math.log1p(max(mu_annual, -0.9999))
        drift = (mu_cont - 0.5 * sigma * sigma) * dt

        for goal_label, horizon_months in _resolve_horizons_for_goal(as_of_date, goal):
            rng = np.random.default_rng(None if seed is None else seed + run_counter)
            run_counter += 1
            z_shocks = rng.standard_normal((paths, horizon_months))
            growth_factors = np.exp(drift + vol_step * z_shocks)

            terminal, first_reach = _simulate_paths(
                float(current_eur),
                float(monthly_contrib),
                float(target_eur),
                growth_factors,
            )

            success_prob = float(np.mean(terminal >= float(target_eur)) * 100.0)
            p10_raw, p50_raw, p90_raw = (
                float(x) for x in np.percentile(terminal, [10.0, 50.0, 90.0])
            )
            p10_eur = Decimal(f"{max(0.0, p10_raw):.2f}")
            p50_eur = Decimal(f"{max(0.0, p50_raw):.2f}")
            p90_eur = Decimal(f"{max(0.0, p90_raw):.2f}")

            if float(current_eur) >= float(target_eur):
                median_reach_months: int | None = 0
            else:
                med_reach = float(np.median(first_reach))
                median_reach_months = (
                    int(round(med_reach)) if med_reach <= horizon_months else None
                )

            required_monthly = _solve_required_monthly_contribution(
                float(current_eur),
                float(target_eur),
                growth_factors,
            )

            results.append(
                MonteCarloResult(
                    goal_name=goal_label,
                    goal_kind=goal.kind,
                    target_eur=target_eur,
                    current_eur=current_eur,
                    horizon_months=horizon_months,
                    paths=paths,
                    expected_return_pct=float(goal.expected_return_pct),
                    annual_volatility_pct=vol_pct,
                    monthly_contribution_eur=monthly_contrib,
                    success_probability_pct=round(success_prob, 2),
                    p10_eur=p10_eur,
                    p50_eur=p50_eur,
                    p90_eur=p90_eur,
                    median_reach_months=median_reach_months,
                    required_monthly_contribution_80pct=required_monthly,
                )
            )

    return results


__all__ = ["simulate_goals"]
