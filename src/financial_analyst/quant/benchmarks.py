"""Deterministic benchmark excess-return, beta, alpha, tracking error, and capture engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from financial_analyst.quant.risk import _daily_returns_series
from financial_analyst.schemas.analysis import BenchmarkComparison, BenchmarkReport
from financial_analyst.schemas.portfolio import PortfolioSnapshot, PricePoint

_TRADING_DAYS_PER_YEAR = 252.0
_EPS = 1e-12


def _finite_or_none(val: float) -> float | None:
    return val if math.isfinite(val) else None


def analyze_benchmarks(
    snapshot: PortfolioSnapshot,
    extra_series: dict[str, list[PricePoint]] | None = None,
    risk_free_rate_pct: float = 3.0,
) -> BenchmarkReport:
    """Compare portfolio TWR and daily return series against configured benchmarks."""
    perf = snapshot.performance
    comparisons: list[BenchmarkComparison] = []
    notes: list[str] = []

    if not perf.benchmarks:
        notes.append("No benchmark series or TWR comparisons configured in snapshot.")
        return BenchmarkReport(as_of=snapshot.as_of, comparisons=[], notes=notes)

    merged_series: dict[str, list[PricePoint]] = {
        **snapshot.price_history,
        **(extra_series or {}),
    }
    port_returns = _daily_returns_series(snapshot.net_worth_series)
    rf_daily = (1.0 + float(risk_free_rate_pct) / 100.0) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0

    for bench_name, bench_twr_map in sorted(perf.benchmarks.items()):
        period_returns: dict[str, float] = {}
        bench_returns: dict[str, float] = {}
        excess_returns: dict[str, float] = {}

        for horizon, bench_val in bench_twr_map.items():
            port_val = perf.twr_pct.get(horizon)
            if (
                port_val is not None
                and bench_val is not None
                and math.isfinite(port_val)
                and math.isfinite(bench_val)
            ):
                period_returns[horizon] = round(float(port_val), 2)
                bench_returns[horizon] = round(float(bench_val), 2)
                excess_returns[horizon] = round(float(port_val) - float(bench_val), 2)

        beta: float | None = None
        ann_alpha_pct: float | None = None
        tracking_error_pct: float | None = None
        info_ratio: float | None = None
        upside_capture: float | None = None
        downside_capture: float | None = None

        raw_bench_series = merged_series.get(bench_name) or []
        bench_daily = _daily_returns_series(raw_bench_series)
        if len(port_returns) >= 2 and len(bench_daily) >= 2:
            aligned = pd.concat(
                [port_returns.rename("port"), bench_daily.rename("bench")],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) >= 2:
                p_arr = aligned["port"].to_numpy(dtype=np.float64)
                b_arr = aligned["bench"].to_numpy(dtype=np.float64)
                b_var = float(np.var(b_arr, ddof=1))
                if b_var > _EPS:
                    cov_pb = float(np.cov(p_arr, b_arr, ddof=1)[0, 1])
                    beta_val = cov_pb / b_var
                    beta = _finite_or_none(round(beta_val, 4))

                    p_ex = float(np.mean(p_arr - rf_daily)) * _TRADING_DAYS_PER_YEAR
                    b_ex = float(np.mean(b_arr - rf_daily)) * _TRADING_DAYS_PER_YEAR
                    ann_alpha_pct = _finite_or_none(round((p_ex - beta_val * b_ex) * 100.0, 2))

                active = p_arr - b_arr
                te_daily = float(np.std(active, ddof=1))
                if te_daily > _EPS:
                    te_ann = te_daily * math.sqrt(_TRADING_DAYS_PER_YEAR)
                    tracking_error_pct = _finite_or_none(round(te_ann * 100.0, 2))
                    active_ann = float(np.mean(active)) * _TRADING_DAYS_PER_YEAR
                    info_ratio = _finite_or_none(round(active_ann / te_ann, 2))

                up_mask = b_arr > 0.0
                if np.any(up_mask) and abs(float(np.mean(b_arr[up_mask]))) > _EPS:
                    up_ratio = float(np.mean(p_arr[up_mask])) / float(np.mean(b_arr[up_mask]))
                    upside_capture = _finite_or_none(round(up_ratio * 100.0, 2))

                down_mask = b_arr < 0.0
                if np.any(down_mask) and abs(float(np.mean(b_arr[down_mask]))) > _EPS:
                    down_ratio = float(np.mean(p_arr[down_mask])) / float(
                        np.mean(b_arr[down_mask])
                    )
                    downside_capture = _finite_or_none(round(down_ratio * 100.0, 2))

        if beta is None:
            notes.append(
                f"Daily price series unavailable for benchmark '{bench_name}'; "
                "TWR excess returns reported without daily beta/alpha."
            )

        comparisons.append(
            BenchmarkComparison(
                benchmark=bench_name,
                period_returns_pct=period_returns,
                benchmark_returns_pct=bench_returns,
                excess_return_pct=excess_returns,
                beta=beta,
                annualized_alpha_pct=ann_alpha_pct,
                tracking_error_pct=tracking_error_pct,
                information_ratio=info_ratio,
                upside_capture_pct=upside_capture,
                downside_capture_pct=downside_capture,
            )
        )

    return BenchmarkReport(as_of=snapshot.as_of, comparisons=comparisons, notes=notes)


__all__ = ["analyze_benchmarks"]
