# Financial-Analyst-Agent Instructions

Read-only LangGraph multi-agent portfolio intelligence, deterministic quant engine, FastAPI service, CLI (`analyst`), and Streamlit workbench (`playground.py`) designed for **Sangam**.

## Core Invariants

- **Read-Only Guarantee:** Keep zero trade execution, order placement, or account-mutation endpoints/tools.
- **Deterministic Quant First:** Compute all portfolio math (`risk.py`, `rebalance.py`, `tax_optimizer.py`, `monte_carlo.py`, `scenarios.py`, `benchmarks.py`, `screener.py`) in `src/financial_analyst/quant/`. Keep LLM calls strictly for orchestration synthesis (`BullBearThesisAgent` on `asset_deep_dive`, `CriticSynthesizerAgent`).
- **Jurisdiction Isolation:** Isolate India FY INR (`upstox`, ₹1,25,000 LTCG exemption) from EUR buckets (`ibkr`, `binance`), suppress incomplete cost/gain fields (`reconciliation_status != "ok"` or `cost_status != "ok"`), and fail closed when currency FX is missing.
- **Secret Isolation:** Keep API keys in `SecretStr` and ephemeral `X-LLM-Api-Key` / `X-LLM-Provider` headers strictly in memory; validate for echoed secrets *before* running `scrub_secrets`.
- **Untrusted Input Framing:** Wrap external news, quotes, broker labels, and alerts via `sanitize_untrusted_text`.

## Agent Skills (`.agents/skills/`)

Reach for the specific skill when working on that graph node or its backing engines:

- [`supervisor-router`](.agents/skills/supervisor-router/SKILL.md) — Intent classification, word-boundary routing, target-asset extraction, and parallel `Send` fan-out.
- [`portfolio-quant-analyst`](.agents/skills/portfolio-quant-analyst/SKILL.md) — Risk metrics, correlations, 7d movers, benchmark alpha/beta, and stress/what-if scenarios.
- [`tax-rebalance-strategist`](.agents/skills/tax-rebalance-strategist/SKILL.md) — Cent-exact rebalancer, India FY vs. EUR tax harvesting, FIRE Monte Carlo, and underweight ETF screener.
- [`market-macro-researcher`](.agents/skills/market-macro-researcher/SKILL.md) — Yahoo Finance symbol resolution, EUR history conversion, and sanitized DuckDuckGo research.
- [`bull-bear-thesis-analyst`](.agents/skills/bull-bear-thesis-analyst/SKILL.md) — Per-asset Bull/Bear thesis cards and `asset_deep_dive` fast-tier debate synthesis.
- [`critic-grounding-synthesizer`](.agents/skills/critic-grounding-synthesizer/SKILL.md) — Grounding check, `as_of`/completeness disclosures, numeric-last-column markdown tables, secret redaction, and `AdvisoryBrief`.

See [PLAN.md](PLAN.md) for current delivery status and upcoming roadmap.

## Verification Commands

```bash
uv run ruff check src tests playground.py financial_agent.py
uv run mypy src tests playground.py
uv run pytest -v --tb=short
```
