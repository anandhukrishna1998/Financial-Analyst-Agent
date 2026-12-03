---
name: portfolio-quant-analyst
description: >-
  Run deterministic portfolio risk, correlation, 7-day movers, benchmark alpha/beta,
  and stress-test what-if simulations. Use when modifying PortfolioQuantAgent or quantitative
  engines in risk.py, benchmarks.py, and scenarios.py.
---

# Portfolio Quant Analyst (`PortfolioQuantAgent`)

Source of truth: [`specialists.py`](../../../src/financial_analyst/agents/specialists.py) (`PortfolioQuantAgent`), [`risk.py`](../../../src/financial_analyst/quant/risk.py), [`benchmarks.py`](../../../src/financial_analyst/quant/benchmarks.py), and [`scenarios.py`](../../../src/financial_analyst/quant/scenarios.py).

## Tools & Outputs (`quant_findings`)

1. **`quant_risk` (`analyze_risk`, `compute_movers`):**
   - Computes Sharpe, Sortino, Max Drawdown, Calmar, 95% daily VaR/CVaR, per-asset aggregated HHI (`effective_holdings`), diversification ratio, correlation matrix, and 7-day EUR/% movers.
   - Preserves `NaN` breaks across non-positive valuation gaps instead of bridging multi-day jumps.
2. **`lookthrough_xray`:** Summarizes `snapshot.lookthrough` (`coverage_pct`, top 5 underlying holdings, sectors, countries, `overlap_pairs`).
3. **`benchmark_alpha` (`analyze_benchmarks`):** Computes period TWR excess returns vs. `snapshot.performance.benchmarks` (`URTH`, `^NSEI`) and, when aligned daily price series exist, beta, annualized Jensen's alpha, tracking error, information ratio, and up/down capture.
4. **`stress_scenarios` (`run_stress_suite`, `parse_what_if_question`):** Runs 4 default market/FX stress shocks plus any custom reallocation/crash scenario parsed from `state["question"]`.

## Guardrails & Completion Criteria

- **Zero LLM math:** Perform all numeric calculations deterministically in `quant/` using `Decimal`, `numpy`, and `pandas` with finite-number validation.
- **No input mutation:** Scenario runs compute stressed holdings/drift on derived dictionaries without mutating `snapshot`.
- **Verification:** Covered by `tests/test_risk.py` and `tests/test_tier1_engines.py`.
