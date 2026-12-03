---
name: supervisor-router
description: >-
  Route portfolio queries in Financial-Analyst-Agent across quick Q&A, specialist branches,
  or full investment committee. Use when editing intent classification, specialist fan-out,
  or target-asset extraction in the LangGraph supervisor.
---

# Supervisor Router (`supervisor_node`)

Source of truth: [`specialists.py`](../../../src/financial_analyst/agents/specialists.py) (`supervisor_node`, `classify_intent`, `select_specialists`, `_extract_target_assets`), [`graph.py`](../../../src/financial_analyst/agents/graph.py) (`_route_from_supervisor`), and [`state.py`](../../../src/financial_analyst/agents/state.py) (`IntentKind`).

## Responsibilities

1. **Intent Classification (`classify_intent`):** Map `(question, mode)` deterministically with zero LLM cost into one of 7 `IntentKind` paths:
   - `mode == "brief"` → `weekly_brief` (`portfolio_quant`, `tax_rebalance`, `market_macro`)
   - `mode == "audit"` → `full_committee` (`portfolio_quant`, `tax_rebalance`, `market_macro`)
   - `quick_qa` → `[]` (bypass specialists straight to `critic_synthesizer`)
   - `portfolio_health` → `["portfolio_quant"]` (risk, benchmarks, scenarios, look-through)
   - `rebalance_tax` → `["portfolio_quant", "tax_rebalance"]` (risk, rebalance, India FY/EUR tax, screener)
   - `goal_fire` → `["portfolio_quant", "tax_rebalance"]`
   - `asset_deep_dive` → `["portfolio_quant", "market_macro"]` (also triggers LLM debate in `bull_bear_thesis`)
2. **Target Extraction (`_extract_target_assets`):** Match up to 3 holdings mentioned in `question` using token-boundary regex (`_matches_token`), or fall back to top 3 holdings by `value_eur`.
3. **Parallel Fan-Out (`_route_from_supervisor`):** Emit `LangGraph` `Send(node_name, state)` objects for parallel execution, or `Send("critic_synthesizer", state)` when `selected_specialists` is empty.

## Guardrails & Completion Criteria

- **Word boundaries required:** Keep compiled `\b` / token-boundary regexes so substrings (`"various"` vs. `"var"`, `"gossip"` vs. `"sip"`, `"fired"` vs. `"fire"`, `"whether"` vs. `"ETH"`) never misroute.
- **Verification:** Covered by `tests/test_agents_graph.py` (`test_supervisor_routes_quick_qa_vs_full_committee_and_weekly_brief`, `test_intent_classification_and_asset_matching_use_word_boundaries`).
