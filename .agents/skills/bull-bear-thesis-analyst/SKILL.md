---
name: bull-bear-thesis-analyst
description: >-
  Synthesize balanced Bull vs. Bear thesis cards and fast-tier debate memos for target
  holdings from verified quant, rebalance/tax, and market findings. Use when modifying
  BullBearThesisAgent in specialists.py or LangGraph thesis fan-in in graph.py.
---

# Bull vs. Bear Thesis Analyst (`BullBearThesisAgent`)

Source of truth: [`specialists.py`](../../../src/financial_analyst/agents/specialists.py) (`BullBearThesisAgent`), [`graph.py`](../../../src/financial_analyst/agents/graph.py) (`bull_bear_thesis` node), and [`llm/router.py`](../../../src/financial_analyst/llm/router.py).

## Workflow & Routing Behavior

1. **Active Intents:** Runs only when `intent in {"asset_deep_dive", "full_committee"}`; returns `{}` on all other intents so `quick_qa`, `portfolio_health`, `rebalance_tax`, and `weekly_brief` pay zero extra overhead.
2. **Deterministic Thesis Cards (`cards`):** Builds Bull and Bear bullet points for up to 3 `target_assets` using:
   - Cost-basis gain/drawdown (only when `reconciliation_status == "ok"` and `cost_status == "ok"` — otherwise flags incomplete cost basis as a Bear risk)
   - Single-asset concentration (`weight_pct >= 20%`) and rebalance drift (`gap_pct`)
   - Trailing 7-day price trend (`movers_7d`) and market `trailing_pe`
3. **LLM Debate Memo (`intent == "asset_deep_dive"` only):**
   - Calls `LLMRouter.complete(tier="fast", ...)` to synthesize a concise Bull vs. Bear debate memo from the verified cards (`debate_memo`), then scrubs all known secrets via `scrub_secrets`.
   - **Important:** Skips LLM invocation on `full_committee` / `audit` so committee audits do not consume extra LLM calls before `CriticSynthesizerAgent`.

## Guardrails & Completion Criteria

- **Sanitized context:** Wrap external asset/class strings with `sanitize_untrusted_text(..., wrap=True)` before storing or sending to `LLMRouter`.
- **Verification:** Covered by `tests/test_agents_graph.py` (`test_bull_bear_thesis_agent_runs_debate_on_asset_deep_dive`).
