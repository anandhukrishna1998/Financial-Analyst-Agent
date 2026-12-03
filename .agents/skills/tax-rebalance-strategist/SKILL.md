---
name: tax-rebalance-strategist
description: >-
  Compute cent-exact portfolio rebalancing, jurisdiction-isolated India FY (INR) vs.
  EUR tax harvesting, FIRE Monte Carlo projections, and underweight ETF screening.
  Use when modifying TaxRebalanceAgent or rebalance.py, tax_optimizer.py, monte_carlo.py, and screener.py.
---

# Tax & Rebalance Strategist (`TaxRebalanceAgent`)

Source of truth: [`specialists.py`](../../../src/financial_analyst/agents/specialists.py) (`TaxRebalanceAgent`), [`rebalance.py`](../../../src/financial_analyst/quant/rebalance.py), [`tax_optimizer.py`](../../../src/financial_analyst/quant/tax_optimizer.py), [`monte_carlo.py`](../../../src/financial_analyst/quant/monte_carlo.py), and [`screener.py`](../../../src/financial_analyst/quant/screener.py).

## Tools & Outputs (`tax_rebalance_findings`)

1. **`rebalance_plan` (`build_rebalance_plan`):** Computes zero-sell `new_cash_allocations` summing to `add_eur` to the exact cent and net-zero (`buys == sells`) full rebalance trades after quantizing bucket EUR values to `0.01`.
2. **`tax_optimizer` (`analyze_tax_opportunities`):**
   - Strictly isolates **India FY (INR, Upstox)** from **EUR bucket (IBKR/Binance)** — never cross-offsets losses across jurisdictions.
   - Tracks India FY `₹1,25,000` (`125000.00 INR`) LTCG remaining headroom with case-insensitive FX lookup via `lookup_fx_rate`, flags profitable `320..365`-day lots for `hold_for_long_term` watch, and excludes holdings with `reconciliation_status != "ok"` or `cost_status != "ok"`.
3. **`goals_monte_carlo` (`simulate_goals`):** Runs vectorized GBM Monte Carlo (`seed=42`, P10/P50/P90, 80%-confidence binary-search monthly contribution solver); returns `[]` immediately when `snapshot.goals` is empty.
4. **`candidate_screener` (`screen_underweight_candidates`):** Matches underweight target classes (including zero-holding classes like `debt`) to curated EUR UCITS (`AGGH.DE`, `XEON.DE`, `SGLD.L`, `VWCE.DE`) and India NSE (`LIQUIDBEES.NS`, `GOLDBEES.NS`, `NIFTYBEES.NS`) ETFs.

## Guardrails & Completion Criteria

- **Tax exclusion mandatory:** Never emit gain/loss-harvest candidates for unreconciled or missing-cost-basis assets, or Upstox lots missing both `unrealized_gain_native` and `INR` FX.
- **Verification:** Covered by `tests/test_rebalance_tax_mc.py` and `tests/test_tier1_engines.py`.
