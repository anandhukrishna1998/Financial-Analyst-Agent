"""Deterministic quantitative risk, concentration, correlation, and 7-day movers engine."""

from __future__ import annotations

import math
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from financial_analyst.schemas.analysis import MoverItem, RiskMetrics
from financial_analyst.schemas.portfolio import Holding, PortfolioSnapshot, PricePoint

_TRADING_DAYS_PER_YEAR = 252.0
_EPS = 1e-12
_INSUFFICIENT_HISTORY_NOTE = "insufficient_price_history"


def _finite_or_none(value: float | None) -> float | None:
    """Return a plain finite float or None if non-finite."""
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _finite_or_zero(value: float | None) -> float:
    """Return a plain finite float or 0.0 if None or non-finite."""
    finite = _finite_or_none(value)
    return finite if finite is not None else 0.0


def _append_unique(items: list[str], value: str) -> None:
    """Append ``value`` to ``items`` while preserving insertion order."""
    if value not in items:
        items.append(value)


def _normalize_series(points: list[PricePoint]) -> list[tuple[date, Decimal]]:
    """Parse, deduplicate by ISO date, and sort price points ascending."""
    by_date: dict[date, Decimal] = {}
    for point in points:
        try:
            dt = date.fromisoformat(point.date[:10])
        except ValueError:
            continue
        if point.value_eur.is_finite():
            by_date[dt] = point.value_eur
    return sorted(by_date.items(), key=lambda item: item[0])


def _daily_returns_series(points: list[PricePoint]) -> pd.Series:
    """Compute a clean daily simple return series without bridging non-positive gaps."""
    normalized = _normalize_series(points)
    if len(normalized) < 2:
        return pd.Series(dtype="float64")
    dates = [dt for dt, _ in normalized]
    values = [float(val) if val > Decimal("0") else np.nan for _, val in normalized]
    series = pd.Series(values, index=pd.Index(dates), dtype="float64")
    returns = series.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    return returns


def _group_weights_pct(
    holdings: list[Holding],
    total_value: float,
    key_fn: str,
) -> dict[str, float]:
    """Compute sorted concentration percentages grouped by a Holding attribute."""
    if total_value <= _EPS:
        return {}
    totals: dict[str, float] = {}
    for holding in holdings:
        key = str(getattr(holding, key_fn))
        totals[key] = totals.get(key, 0.0) + float(holding.value_eur)
    percentages = {
        key: _finite_or_zero(val / total_value * 100.0)
        for key, val in totals.items()
        if val > 0.0
    }
    return dict(sorted(percentages.items(), key=lambda item: item[1], reverse=True))


def _build_correlation_matrix(
    return_series: dict[str, pd.Series],
) -> dict[str, dict[str, float]]:
    """Build a symmetric finite correlation matrix with 1.0 on the diagonal."""
    if not return_series:
        return {}

    assets = list(return_series.keys())
    aligned = pd.DataFrame(return_series).dropna(how="any")
    can_use_aligned = len(aligned) >= 2 and all(
        float(aligned[col].std(ddof=1)) > _EPS for col in assets
    )

    matrix: dict[str, dict[str, float]] = {asset: {} for asset in assets}

    if can_use_aligned:
        corr_arr = aligned[assets].corr().to_numpy(dtype=np.float64)
        for i, asset_a in enumerate(assets):
            matrix[asset_a][asset_a] = 1.0
            for j in range(i + 1, len(assets)):
                asset_b = assets[j]
                raw_ab = float(corr_arr[i, j])
                raw_ba = float(corr_arr[j, i])
                if math.isfinite(raw_ab) and math.isfinite(raw_ba):
                    sym = max(-1.0, min(1.0, 0.5 * (raw_ab + raw_ba)))
                    matrix[asset_a][asset_b] = sym
                    matrix[asset_b][asset_a] = sym
        return matrix

    for i, asset_a in enumerate(assets):
        matrix[asset_a][asset_a] = 1.0
        for j in range(i + 1, len(assets)):
            asset_b = assets[j]
            pair_df = pd.concat(
                [return_series[asset_a], return_series[asset_b]],
                axis=1,
                join="inner",
            ).dropna()
            if len(pair_df) < 2:
                continue
            std_a = float(pair_df.iloc[:, 0].std(ddof=1))
            std_b = float(pair_df.iloc[:, 1].std(ddof=1))
            if std_a <= _EPS or std_b <= _EPS:
                continue
            raw_corr = float(pair_df.iloc[:, 0].corr(pair_df.iloc[:, 1]))
            if math.isfinite(raw_corr):
                clamped = max(-1.0, min(1.0, raw_corr))
                matrix[asset_a][asset_b] = clamped
                matrix[asset_b][asset_a] = clamped

    return matrix


def _compute_diversification_ratio(
    holding_returns: dict[str, pd.Series],
    asset_weights: dict[str, float],
) -> float | None:
    """Compute covariance-based diversification ratio across aligned holding returns."""
    if not holding_returns:
        return None
    aligned = pd.DataFrame(holding_returns).dropna(how="any")
    if len(aligned) < 2:
        return None

    active_assets = [
        col
        for col in aligned.columns
        if asset_weights.get(str(col), 0.0) > _EPS and float(aligned[col].std(ddof=1)) > _EPS
    ]
    if not active_assets:
        return None

    aligned = aligned[active_assets]
    raw_weights = np.array([asset_weights[asset] for asset in active_assets], dtype=np.float64)
    weight_sum = float(np.sum(raw_weights))
    if weight_sum <= _EPS:
        return None
    weights = raw_weights / weight_sum

    cov_annual = aligned.cov().to_numpy(dtype=np.float64) * _TRADING_DAYS_PER_YEAR
    asset_vols = np.sqrt(np.maximum(0.0, np.diag(cov_annual)))
    weighted_avg_vol = float(np.dot(weights, asset_vols))
    port_var = float(weights @ cov_annual @ weights)
    port_vol = math.sqrt(max(0.0, port_var))

    if port_vol <= _EPS or weighted_avg_vol <= _EPS:
        return None

    ratio = weighted_avg_vol / port_vol
    if 1.0 - 1e-9 <= ratio < 1.0:
        ratio = 1.0
    return _finite_or_none(ratio)


def analyze_risk(
    snapshot: PortfolioSnapshot,
    extra_series: dict[str, list[PricePoint]] | None = None,
    risk_free_rate_pct: float = 3.0,
) -> RiskMetrics:
    """Compute deterministic portfolio risk, concentration, and correlation metrics."""
    notes: list[str] = []
    insufficient_history_assets: list[str] = []
    rf_pct = _finite_or_zero(risk_free_rate_pct)

    # 1. Portfolio-level time-series risk metrics from net_worth_series.
    nw_normalized = _normalize_series(snapshot.net_worth_series)
    observations = len(nw_normalized)
    positive_values = [float(val) for _, val in nw_normalized if val > Decimal("0")]

    annualized_return_pct: float | None = None
    annualized_volatility_pct: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    max_drawdown_pct: float | None = None
    calmar_ratio: float | None = None
    var_95_daily_pct: float | None = None
    cvar_95_daily_pct: float | None = None

    if observations < 2 or len(positive_values) < 2:
        _append_unique(notes, _INSUFFICIENT_HISTORY_NOTE)
    else:
        raw_nw_series = pd.Series(
            [float(val) if val > Decimal("0") else np.nan for _, val in nw_normalized],
            dtype="float64",
        )
        returns_series = (
            raw_nw_series.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
        )
        returns_arr = returns_series.to_numpy(dtype=np.float64)
        values_arr = np.array(positive_values, dtype=np.float64)

        if len(returns_arr) < 1:
            _append_unique(notes, _INSUFFICIENT_HISTORY_NOTE)
        else:
            compounded = float(np.prod(1.0 + returns_arr))
            if compounded > 0.0:
                ann_ret = (compounded ** (_TRADING_DAYS_PER_YEAR / len(returns_arr)) - 1.0) * 100.0
            else:
                ann_ret = -100.0
            annualized_return_pct = _finite_or_none(ann_ret)

            running_max = np.maximum.accumulate(values_arr)
            drawdowns = (values_arr / running_max) - 1.0
            max_drawdown_pct = _finite_or_none(float(np.min(drawdowns)) * 100.0)

            var_95_daily = float(np.percentile(returns_arr, 5))
            tail_returns = returns_arr[returns_arr <= var_95_daily]
            cvar_95_daily = (
                float(np.mean(tail_returns)) if len(tail_returns) > 0 else var_95_daily
            )
            var_95_daily_pct = _finite_or_none(var_95_daily * 100.0)
            cvar_95_daily_pct = _finite_or_none(cvar_95_daily * 100.0)

            if len(returns_arr) >= 2:
                daily_vol = float(np.std(returns_arr, ddof=1))
                annualized_volatility_pct = _finite_or_none(
                    daily_vol * math.sqrt(_TRADING_DAYS_PER_YEAR) * 100.0
                )
                if daily_vol <= _EPS:
                    _append_unique(notes, _INSUFFICIENT_HISTORY_NOTE)
                else:
                    rf_daily = (1.0 + rf_pct / 100.0) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0
                    excess = returns_arr - rf_daily
                    mean_excess = float(np.mean(excess))
                    sharpe_ratio = _finite_or_none(
                        mean_excess / daily_vol * math.sqrt(_TRADING_DAYS_PER_YEAR)
                    )
                    downside = np.minimum(excess, 0.0)
                    downside_dev = math.sqrt(float(np.mean(downside**2)))
                    if downside_dev > _EPS:
                        sortino_ratio = _finite_or_none(
                            mean_excess / downside_dev * math.sqrt(_TRADING_DAYS_PER_YEAR)
                        )
            else:
                _append_unique(notes, _INSUFFICIENT_HISTORY_NOTE)

            if (
                annualized_return_pct is not None
                and max_drawdown_pct is not None
                and abs(max_drawdown_pct) > _EPS
            ):
                calmar_ratio = _finite_or_none(annualized_return_pct / abs(max_drawdown_pct))

    # 2. Concentration & HHI metrics from holdings and lookthrough sectors.
    total_value = sum(float(h.value_eur) for h in snapshot.holdings)
    hhi = 0.0
    effective_holdings = 0.0
    top_holding_weight_pct = 0.0
    top_3_weight_pct = 0.0
    top_5_weight_pct = 0.0
    asset_weights: dict[str, float] = {}

    if total_value > _EPS:
        for holding in snapshot.holdings:
            weight = float(holding.value_eur) / total_value
            asset_weights[holding.asset] = asset_weights.get(holding.asset, 0.0) + weight

        aggregated_weights = list(asset_weights.values())
        hhi = _finite_or_zero(sum(w * w for w in aggregated_weights))
        effective_holdings = _finite_or_zero(1.0 / hhi) if hhi > _EPS else 0.0

        sorted_pcts = sorted((w * 100.0 for w in aggregated_weights), reverse=True)
        top_holding_weight_pct = _finite_or_zero(sorted_pcts[0])
        top_3_weight_pct = _finite_or_zero(sum(sorted_pcts[:3]))
        top_5_weight_pct = _finite_or_zero(sum(sorted_pcts[:5]))

    broker_concentration = _group_weights_pct(snapshot.holdings, total_value, "platform")
    currency_concentration = _group_weights_pct(snapshot.holdings, total_value, "currency")
    sector_concentration = dict(
        sorted(
            (
                (sector, _finite_or_zero(weight))
                for sector, weight in snapshot.lookthrough.sectors.items()
                if math.isfinite(weight)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    # 3. Asset-level return alignment, correlation matrix, and diversification ratio.
    merged_history: dict[str, list[PricePoint]] = {
        **snapshot.price_history,
        **(extra_series or {}),
    }

    holding_returns: dict[str, pd.Series] = {}
    all_returns: dict[str, pd.Series] = {}
    matched_history_keys: set[str] = set()

    for holding in snapshot.holdings:
        asset_key = holding.asset
        if asset_key in holding_returns or asset_key in insufficient_history_assets:
            continue
        if merged_history.get(asset_key):
            matched_key: str | None = asset_key
            raw_points = merged_history[asset_key]
        elif merged_history.get(holding.ticker):
            matched_key = holding.ticker
            raw_points = merged_history[holding.ticker]
        else:
            matched_key = None
            raw_points = []

        matched_history_keys.add(asset_key)
        if matched_key is not None:
            matched_history_keys.add(matched_key)

        ret_series = _daily_returns_series(raw_points)
        if len(ret_series) < 2 or float(ret_series.std(ddof=1)) <= _EPS:
            _append_unique(insufficient_history_assets, asset_key)
            _append_unique(notes, _INSUFFICIENT_HISTORY_NOTE)
        else:
            holding_returns[asset_key] = ret_series
            all_returns[asset_key] = ret_series

    for key, raw_points in merged_history.items():
        if key in matched_history_keys or key in all_returns or key in insufficient_history_assets:
            continue
        ret_series = _daily_returns_series(raw_points)
        if len(ret_series) >= 2 and float(ret_series.std(ddof=1)) > _EPS:
            all_returns[key] = ret_series

    correlation_matrix = _build_correlation_matrix(all_returns)
    diversification_ratio = _compute_diversification_ratio(holding_returns, asset_weights)

    return RiskMetrics(
        as_of=snapshot.as_of,
        observations=observations,
        risk_free_rate_pct=rf_pct,
        annualized_return_pct=annualized_return_pct,
        annualized_volatility_pct=annualized_volatility_pct,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        max_drawdown_pct=max_drawdown_pct,
        calmar_ratio=calmar_ratio,
        var_95_daily_pct=var_95_daily_pct,
        cvar_95_daily_pct=cvar_95_daily_pct,
        hhi=hhi,
        effective_holdings=effective_holdings,
        top_holding_weight_pct=top_holding_weight_pct,
        top_3_weight_pct=top_3_weight_pct,
        top_5_weight_pct=top_5_weight_pct,
        diversification_ratio=diversification_ratio,
        broker_concentration=broker_concentration,
        currency_concentration=currency_concentration,
        sector_concentration=sector_concentration,
        correlation_matrix=correlation_matrix,
        insufficient_history_assets=insufficient_history_assets,
        notes=notes,
    )


def compute_movers(snapshot: PortfolioSnapshot, days: int = 7) -> list[MoverItem]:
    """Compute holding price and EUR value movers over a trailing ``days`` window.

    Results are sorted descending by percentage change (gainers first, losers last).
    """
    if days < 1:
        raise ValueError("days must be >= 1")

    movers: list[MoverItem] = []
    for holding in snapshot.holdings:
        raw_points = (
            snapshot.price_history.get(holding.asset)
            or snapshot.price_history.get(holding.ticker)
            or []
        )
        normalized = _normalize_series(raw_points)
        if len(normalized) < 2:
            continue

        end_dt, end_price = normalized[-1]
        target_dt = end_dt - timedelta(days=days)

        start_candidate: tuple[date, Decimal] | None = None
        for dt, price in normalized[:-1]:
            if dt <= target_dt:
                start_candidate = (dt, price)
            else:
                break
        if start_candidate is None:
            start_candidate = normalized[0]

        start_dt, start_price = start_candidate
        if start_dt >= end_dt or start_price <= Decimal("0"):
            continue

        actual_days = (end_dt - start_dt).days
        change_pct = float((end_price - start_price) / start_price * Decimal("100"))
        if not math.isfinite(change_pct):
            continue

        change_eur = ((end_price - start_price) * holding.quantity).quantize(Decimal("0.01"))
        if not change_eur.is_finite():
            continue

        movers.append(
            MoverItem(
                asset=holding.asset,
                ticker=holding.ticker,
                name=holding.name,
                platform=holding.platform,
                change_pct=change_pct,
                change_eur=change_eur,
                start_price_eur=start_price,
                end_price_eur=end_price,
                days=actual_days,
            )
        )

    movers.sort(key=lambda item: (-item.change_pct, -abs(item.change_eur), item.asset))
    return movers


__all__ = ["analyze_risk", "compute_movers"]
