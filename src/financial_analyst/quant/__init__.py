"""Deterministic quantitative finance engines for portfolio analysis."""

from financial_analyst.quant.benchmarks import analyze_benchmarks
from financial_analyst.quant.monte_carlo import simulate_goals
from financial_analyst.quant.rebalance import build_rebalance_plan
from financial_analyst.quant.risk import analyze_risk, compute_movers
from financial_analyst.quant.scenarios import (
    DEFAULT_STRESS_SCENARIOS,
    parse_what_if_question,
    run_stress_scenario,
    run_stress_suite,
)
from financial_analyst.quant.screener import screen_underweight_candidates
from financial_analyst.quant.tax_optimizer import analyze_tax_opportunities

__all__ = [
    "DEFAULT_STRESS_SCENARIOS",
    "analyze_benchmarks",
    "analyze_risk",
    "analyze_tax_opportunities",
    "build_rebalance_plan",
    "compute_movers",
    "parse_what_if_question",
    "run_stress_scenario",
    "run_stress_suite",
    "screen_underweight_candidates",
    "simulate_goals",
]
