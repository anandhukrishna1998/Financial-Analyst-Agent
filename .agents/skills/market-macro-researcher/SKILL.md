---
name: market-macro-researcher
description: >-
  Fetch live Yahoo Finance quotes, fundamentals, EUR-converted 1-month price history,
  and prompt-injection-sanitized DuckDuckGo news snippets. Use when modifying MarketMacroAgent,
  market_data.py, or web_research.py.
---

# Market & Macro Researcher (`MarketMacroAgent`)

Source of truth: [`specialists.py`](../../../src/financial_analyst/agents/specialists.py) (`MarketMacroAgent`), [`market_data.py`](../../../src/financial_analyst/connectors/market_data.py), [`web_research.py`](../../../src/financial_analyst/connectors/web_research.py), and [`_cache.py`](../../../src/financial_analyst/connectors/_cache.py).

## Tools & Outputs (`market_findings`)

1. **`market_data` (`resolve_yahoo_symbol`, `MarketDataTool`):**
   - Resolves IBKR UCITS (`VWCE` → `VWCE.DE`), Upstox equities (`RELIANCE` → `RELIANCE.NS`, preserving hyphenated tickers like `BAJAJ-AUTO.NS`), and Binance crypto (`BTC-EUR`), while returning `None` for Indian mutual fund ISINs (`INF...`) and `SGB`.
   - Fetches TTL-cached quotes (`_first_finite_float` preserving `0.0` prices) and 1-month daily closes converted to canonical EUR (`fx_rates` lookup is case-insensitive).
2. **`web_research` (`WebResearchTool`, `sanitize_untrusted_text`):**
   - Queries DuckDuckGo news (falling back to text search when empty) with TTL caching.
   - Strips ANSI escapes, control/bidi overrides (`Cc`/`Cf`), embedded URL credentials, non-HTTP(S) schemes (`javascript:`), and `[UNTRUSTED_EXTERNAL_TEXT]` marker breakouts or injection patterns.

## Guardrails & Completion Criteria

- **Fail-closed FX conversion:** Return `[]` from `fetch_history` when currency is `None` or non-EUR FX resolution fails — never default unknown currencies `1:1` to EUR.
- **Offline resilience:** External network failures must return structured error dicts or `[]`, never crash graph execution.
- **Untrusted framing:** Wrap all external news snippets/titles/queries cleanly inside `[UNTRUSTED_EXTERNAL_TEXT]...[/UNTRUSTED_EXTERNAL_TEXT]` (`untrusted: True`).
- **Verification:** Covered by `tests/test_connectors.py` and `tests/test_agents_graph.py` (`test_market_macro_sanitizes_spoofed_untrusted_markers_and_wraps_title`).
