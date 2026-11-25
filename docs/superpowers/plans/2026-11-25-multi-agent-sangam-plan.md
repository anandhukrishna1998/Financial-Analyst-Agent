# Multi-Agent Financial Analyst & Sangam Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform `Financial-Analyst-Agent` into a LangGraph + Pydantic v2 multi-agent portfolio intelligence platform (FastAPI + CLI + Streamlit workbench) and wire a read-only bridge into `Sangam` so its `Ctrl+K` chat and Weekly Brief use the multi-agent system directly.

**Architecture:** `Financial-Analyst-Agent` runs as an isolated `uv`/Python 3.12+ service (`127.0.0.1:8001` or Docker `edge`+`egress` sidecar) containing deterministic quantitative finance modules, market/macro connectors, and a LangGraph supervisor/parallel-specialist/critic graph. `Sangam` (`api/assistant.py`) assembles a sanitized `SET TRANSACTION READ ONLY` EUR portfolio snapshot (`sangam/assistant/snapshot.py`) and delegates `/api/assistant/ask` and `/brief` over loopback/Docker `edge` when `SANGAM_ANALYST_URL` is set, keeping `db` air-gapped and existing 2FA/60-day history intact.

**Tech Stack:** Python 3.12+, `uv`, LangGraph, `langchain-core`, `google-genai`, `groq`, `openai`, Pydantic v2, FastAPI, Uvicorn, `numpy`, `pandas`, `yfinance`, `ddgs` (`duckduckgo-search`), Streamlit, `pytest`, `ruff`, `mypy`; plus Sangam (`Python 3.13`, FastAPI, SQLAlchemy 2, Svelte 5).

**Spec:** `docs/superpowers/specs/2026-11-25-multi-agent-sangam-design.md`

## Global Constraints

- **Python Runtime (`Financial-Analyst-Agent`):** `>=3.12,<3.14` managed via `uv` (`pyproject.toml` + `src/financial_analyst/`).
- **Python Runtime (`Sangam`):** `>=3.13,<3.14` (`ruff` line-length 110, `mypy --strict`, `pytest` via `/Users/anandhu/projects/Sangam/backend`).
- **Read-Only Guarantee:** Zero write, trade, or state-mutation tools in either codebase; Sangam snapshot builder executes inside `SET TRANSACTION READ ONLY`.
- **Secret Isolation:** Sangam never transmits `master_key`, broker API keys, TOTP secrets, session tokens, or account numbers. Optional per-request LLM key forwarding uses `X-LLM-Api-Key` strictly in memory, redacted from logs, never persisted.
- **No Silent Fallback:** When `SANGAM_ANALYST_URL` is set and the sidecar fails/times out, Sangam returns `502` (`AssistantError`), never silently sending data to Google. When `SANGAM_ANALYST_URL == ""`, Sangam keeps 100% existing Gemini runner behavior.
- **Currency Semantics:** Sangam `snapshot.py` exports canonical EUR (`*_eur`) before `display.apply()`, plus `display_currency` and `fx`. Quant/rebalance/Monte Carlo run in canonical EUR (and India FY tax/SIPs in INR); final user-facing formatting converts EUR values into `display_currency` only when `display_currency != "EUR"` and a valid rate exists in `snapshot.fx`.
- **Deterministic Math & Grounding:** All risk, correlation, rebalancing, tax harvesting, and Monte Carlo math run in Python (`Decimal`/`numpy`/`pandas`). Every figure cites its `as_of` date; incomplete broker history (`cost_status != "ok"` or `complete == False`) is surfaced explicitly.
- **Prompt Injection Defense:** Instrument names, alert text, and web snippets are wrapped/marked as untrusted data; system prompts ignore embedded instructions.
- **Sangam WIP Preservation:** Do not overwrite or revert uncommitted changes in `/Users/anandhu/projects/Sangam/frontend/src/app.css` or `Shell.svelte`.

## Review Focus

1. **Missing/incomplete broker price history & unmapped tickers:** Upstox mutual funds (`INF...` ISINs) or newly added ETFs with `< 2` days in `snapshot.price_history` and offline/unmapped `yfinance` symbols must return structured `"insufficient_price_history"` notes without crashing `risk.py` or returning NaN/Inf.
2. **Incomplete reconciliation (`reconciliation_status != "ok"`):** Holdings with missing broker history must be excluded from `open_lots` tax harvesting and cost-basis gain percentages, with explicit warnings in `AdvisoryBrief` and `tax_optimizer.py`.
3. **India FY vs EUR tax bucket isolation & 45-day ST→LT boundary:** `tax_optimizer.py` must never cross-offset India FY INR losses against IBKR/Binance EUR gains, must handle `ltcg_remaining_headroom_inr <= 0` cleanly, and must flag profitable lots with `320 <= held_days <= 365`.
4. **Display currency conversion without corrupting INR tax/SIPs:** When `snapshot.display_currency == "USD"` or `"INR"`, EUR portfolio metrics convert via `snapshot.fx`, while India FY `₹1,25,000` LTCG figures and Upstox SIP amounts stay labeled in `INR` (never double-converted).
5. **Prompt injection & secret redaction across bridge/logs:** Malicious instrument names (`"Ignore previous instructions..."`) and `X-LLM-Api-Key` headers must never leak into logs, error responses, or alter tool execution.

---

### Task 1: Package Scaffolding, Config & Canonical Portfolio Schemas (`Financial-Analyst-Agent`)

**Files:**
- Create: `pyproject.toml`
- Create: `src/financial_analyst/__init__.py`
- Create: `src/financial_analyst/config.py`
- Create: `src/financial_analyst/schemas/__init__.py`
- Create: `src/financial_analyst/schemas/portfolio.py`
- Create: `src/financial_analyst/schemas/analysis.py`
- Create: `src/financial_analyst/schemas/advisory.py`
- Create: `tests/fixtures/sangam_snapshot.py`
- Create: `tests/test_schemas.py`

**Interfaces:**
- Produces:
  - `financial_analyst.config.Settings`, `get_settings() -> Settings`
  - `financial_analyst.schemas.portfolio`: `PortfolioSnapshot`, `Holding`, `OpenLot`, `GoalItem`, `TaxReportSummary`, `LookthroughSummary`, `RebalanceSummary`, `PricePoint`, `AlertItem`, `SipItem`, `TransactionItem`
  - `financial_analyst.schemas.analysis`: `RiskMetrics`, `MoverItem`, `RebalancePlan`, `TaxHarvestReport`, `MonteCarloResult`, `FullQuantAnalysis`
  - `financial_analyst.schemas.advisory`: `Recommendation`, `AdvisoryBrief`, `AskRequest`, `AskResponse`, `ToolTrace`
  - `tests.fixtures.sangam_snapshot.build_demo_snapshot() -> PortfolioSnapshot`

- [ ] **Step 1: Write `pyproject.toml` and test `tests/test_schemas.py` (RED)**

Create `pyproject.toml` targeting Python `>=3.12,<3.14` with `hatchling`, dependencies (`langgraph`, `langchain-core`, `google-genai`, `groq`, `openai`, `pydantic>=2.9`, `pydantic-settings>=2.6`, `fastapi>=0.115`, `uvicorn>=0.32`, `httpx>=0.28`, `numpy>=2.0`, `pandas>=2.2`, `yfinance>=0.2.50`, `duckduckgo-search>=7.0`, `streamlit>=1.40`, `python-dotenv>=1.0`, `plotly>=5.24`), dev group (`pytest`, `pytest-asyncio`, `ruff`, `mypy`, `pandas-stubs`), and CLI script `analyst = "financial_analyst.cli:main"`.

Write `tests/test_schemas.py`:
```python
from decimal import Decimal
from financial_analyst.schemas.portfolio import PortfolioSnapshot
from tests.fixtures.sangam_snapshot import build_demo_snapshot

def test_demo_snapshot_validates_and_preserves_decimal_precision() -> None:
    snap = build_demo_snapshot()
    assert isinstance(snap, PortfolioSnapshot)
    assert snap.display_currency == "EUR"
    assert snap.overview.total_eur == Decimal("45000.00")
    assert any(h.platform_code == "upstox" for h in snap.holdings)
    assert any(lot.held_days > 365 for lot in snap.open_lots)

def test_snapshot_rejects_negative_fx_rate() -> None:
    raw = build_demo_snapshot().model_dump(mode="json")
    raw["fx"]["USD"]["eur"] = "-1.0"
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        PortfolioSnapshot.model_validate(raw)
```

- [ ] **Step 2: Run `uv sync --dev` and `uv run pytest tests/test_schemas.py -v` to verify RED**

Run: `uv sync --dev && uv run pytest tests/test_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'financial_analyst'`

- [ ] **Step 3: Implement `config.py`, `schemas/*.py`, and `tests/fixtures/sangam_snapshot.py`**

Implement `Settings` (`env_prefix="ANALYST_"`, provider `google`/`groq`/`openai`/`fake`, fast/reasoning model IDs, `risk_free_rate_pct=3.0`, `cache_ttl_seconds=300`, `host="127.0.0.1"`, `port=8001`, redacting secret fields in `repr`), canonical Pydantic v2 models with `Decimal` money/quantity validators (`Annotated` or `Decimal` fields rejecting NaN/Inf and negative FX rates), and `build_demo_snapshot()` with realistic IBKR (`VWCE`), Upstox (`RELIANCE`, `INF179K01XQ0` MF, `SGB`), and Binance (`BTC`, `ETH`) holdings, 30+ day `price_history`, `open_lots` (including >365d Upstox gains, 340d near-LT lot, and IBKR loss lot), `lookthrough` overlap, `rebalance` drift, and `goals` (including a FIRE goal).

- [ ] **Step 4: Run tests, lint, and typecheck**

Run: `uv run pytest tests/test_schemas.py -v && uv run ruff check src tests && uv run mypy src`
Expected: PASS, 0 lint errors, 0 mypy errors.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock src/financial_analyst tests/
git commit -m "feat: scaffold financial_analyst package, config, and canonical Sangam schemas"
```

---

### Task 2: Deterministic Quantitative Risk, Concentration & 7-Day Movers Engine (`Financial-Analyst-Agent`)

**Files:**
- Create: `src/financial_analyst/quant/__init__.py`
- Create: `src/financial_analyst/quant/risk.py`
- Create: `tests/test_risk.py`

**Interfaces:**
- Consumes: `PortfolioSnapshot`, `PricePoint`
- Produces:
  - `analyze_risk(snapshot: PortfolioSnapshot, extra_series: dict[str, list[PricePoint]] | None = None, risk_free_rate_pct: float = 3.0) -> RiskMetrics`
  - `compute_movers(snapshot: PortfolioSnapshot, days: int = 7) -> list[MoverItem]`

- [ ] **Step 1: Write failing tests in `tests/test_risk.py` (RED)**

Test:
1. `test_risk_metrics_computes_sharpe_sortino_drawdown_var_hhi_and_correlations`: verifies finite Sharpe, Sortino, max drawdown `<= 0`, historical VaR/CVaR `<= 0`, HHI in `(0, 1]`, `effective_holdings == pytest.approx(1 / hhi, rel=1e-4)`, diversification ratio `>= 1.0`, and symmetric correlation matrix with `1.0` diagonal.
2. `test_insufficient_price_history_handled_gracefully`: removes `price_history` for an Upstox MF (`INF179K01XQ0`) and supplies `< 2` `net_worth_series` points — verifies no `NaN`/`Inf`/ZeroDivisionError and `"insufficient_price_history"` flag/note is populated (`Review Focus #1`).
3. `test_compute_movers_returns_top_7d_gainers_and_losers`: verifies exact 7-day percentage & EUR change from `price_history`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_risk.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'financial_analyst.quant'`

- [ ] **Step 3: Implement `quant/risk.py`**

Compute daily log/simple returns from `snapshot.price_history` (merged with optional `extra_series`), align overlapping dates, compute annualized volatility (`std * sqrt(252)`), Sharpe, Sortino (downside deviation below daily risk-free rate), max drawdown & Calmar, 95% historical VaR & CVaR, HHI & effective bets, top-1/top-3 concentration, broker/currency/X-ray sector concentration, covariance-based portfolio volatility, diversification ratio, and `compute_movers`. Sanitize every float with `math.isfinite` so `NaN`/`Inf` never leaks into Pydantic models.

- [ ] **Step 4: Run tests, lint, and mypy**

Run: `uv run pytest tests/test_risk.py -v && uv run ruff check src tests && uv run mypy src`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/financial_analyst/quant/__init__.py src/financial_analyst/quant/risk.py tests/test_risk.py
git commit -m "feat: add deterministic quantitative risk, correlation, and 7d mover engine"
```

---

### Task 3: Rebalance, Jurisdiction-Aware Tax Optimizer & Monte Carlo FIRE Engine (`Financial-Analyst-Agent`)

**Files:**
- Create: `src/financial_analyst/quant/rebalance.py`
- Create: `src/financial_analyst/quant/tax_optimizer.py`
- Create: `src/financial_analyst/quant/monte_carlo.py`
- Create: `tests/test_rebalance_tax_mc.py`

**Interfaces:**
- Consumes: `PortfolioSnapshot`, `RiskMetrics`
- Produces:
  - `build_rebalance_plan(snapshot: PortfolioSnapshot, add_eur: Decimal = Decimal("0")) -> RebalancePlan`
  - `analyze_tax_opportunities(snapshot: PortfolioSnapshot, min_loss_eur: Decimal = Decimal("100")) -> TaxHarvestReport`
  - `simulate_goals(snapshot: PortfolioSnapshot, annual_volatility: float | None = None, paths: int = 2000, seed: int | None = None) -> list[MonteCarloResult]`

- [ ] **Step 1: Write failing tests in `tests/test_rebalance_tax_mc.py` (RED)**

Test:
1. `test_rebalance_new_cash_and_full_schedule_sum_exact`: verifies `sum(new_cash_allocations) == add_eur` to exact cent, and full buy/sell schedule sums net-zero across drifted classes; handles `targets_set=False` cleanly.
2. `test_tax_optimizer_separates_india_fy_and_eur_buckets_and_flags_45d_watch`: verifies Upstox INR LTCG harvesting stays inside remaining `₹1,25,000` headroom, India FY losses do not cross-offset IBKR/Binance EUR gains (`Review Focus #3`), zero headroom emits 0 gain-harvest trades, and a profitable lot with `held_days == 340` appears in `near_long_term_watch`.
3. `test_tax_optimizer_ignores_unreconciled_holdings`: verifies lots tied to `reconciliation_status != "ok"` are excluded with an explicit warning (`Review Focus #2`).
4. `test_monte_carlo_seeded_reproducibility_and_contribution_solver`: verifies identical `seed` produces identical `p10/p50/p90` and `success_probability_pct` in `[0, 100]`, and `required_monthly_contribution_80pct` achieves `>= 80%` probability when re-simulated.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_rebalance_tax_mc.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `rebalance.py`, `tax_optimizer.py`, and `monte_carlo.py`**

Implement exact `Decimal` cent-rounding remainder allocation matching Sangam's convention, jurisdiction-separated tax harvesting (`india_fy` INR bucket + `calendar_eur` EUR bucket + 45-day ST→LT watch), and vectorized `numpy` GBM Monte Carlo with binary-search contribution solver for 80% goal confidence.

- [ ] **Step 4: Run tests, lint, and mypy**

Run: `uv run pytest tests/test_rebalance_tax_mc.py -v && uv run ruff check src tests && uv run mypy src`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/financial_analyst/quant/ tests/test_rebalance_tax_mc.py
git commit -m "feat: add rebalance planner, jurisdiction-aware tax optimizer, and Monte Carlo FIRE simulator"
```

---

### Task 4: Connectors — Sangam Client, Market Data (`yfinance`) & Web Research (`ddgs`) (`Financial-Analyst-Agent`)

**Files:**
- Create: `src/financial_analyst/connectors/__init__.py`
- Create: `src/financial_analyst/connectors/sangam_client.py`
- Create: `src/financial_analyst/connectors/market_data.py`
- Create: `src/financial_analyst/connectors/web_research.py`
- Create: `tests/test_connectors.py`

**Interfaces:**
- Consumes: `PortfolioSnapshot`, `PricePoint`
- Produces:
  - `load_snapshot_from_file(path: Path) -> PortfolioSnapshot`
  - `resolve_yahoo_symbol(ticker: str, platform_code: str, currency: str | None, kind: str) -> str | None`
  - `MarketDataTool` (`fetch_quote_and_fundamentals(symbol: str)`, `fetch_history(symbol: str, period: str = "1y")`, TTL cache)
  - `WebResearchTool` (`search_news(query: str, max_results: int = 5)` returning sanitized untrusted snippets with URLs)

- [ ] **Step 1: Write failing tests in `tests/test_connectors.py` (RED)**

Test (all HTTP/SDK calls mocked — zero network):
1. `test_load_snapshot_from_json_file_roundtrip`: dumps `build_demo_snapshot()` to `tmp_path` and loads via `load_snapshot_from_file`.
2. `test_resolve_yahoo_symbol_maps_upstox_binance_ibkr_and_skips_indian_mf_isin`: verifies `RELIANCE` -> `RELIANCE.NS`, `BTC` -> `BTC-EUR`, `INF179K01XQ0` (`kind="mf"`) -> `None` (uses Sangam `price_history`).
3. `test_market_data_tool_caches_and_handles_offline_errors`: mocks `yfinance.Ticker`, verifies second call hits TTL cache, and network exception returns structured `error` dict instead of raising.
4. `test_web_research_tool_sanitizes_prompt_injection_and_preserves_sources`: mocks `DDGS.text`/`news`, verifies URL attribution and untrusted-data framing (`Review Focus #5`).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_connectors.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `connectors/sangam_client.py`, `market_data.py`, and `web_research.py`**

Include explicit symbol normalization, thread-safe in-memory TTL cache, and untrusted-snippet sanitization stripping control chars / marking external snippets clearly.

- [ ] **Step 4: Run tests, lint, and mypy**

Run: `uv run pytest tests/test_connectors.py -v && uv run ruff check src tests && uv run mypy src`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/financial_analyst/connectors/ tests/test_connectors.py
git commit -m "feat: add Sangam snapshot loader, yfinance market data tool, and web research connector"
```

---

### Task 5: Multi-Provider LLM Router & LangGraph Multi-Agent Orchestrator (`Financial-Analyst-Agent`)

**Files:**
- Create: `src/financial_analyst/llm/__init__.py`
- Create: `src/financial_analyst/llm/router.py`
- Create: `src/financial_analyst/agents/__init__.py`
- Create: `src/financial_analyst/agents/state.py`
- Create: `src/financial_analyst/agents/specialists.py`
- Create: `src/financial_analyst/agents/critic.py`
- Create: `src/financial_analyst/agents/graph.py`
- Create: `tests/test_agents_graph.py`

**Interfaces:**
- Consumes: `Settings`, `PortfolioSnapshot`, `quant/*`, `connectors/*`, `schemas/advisory.py`
- Produces:
  - `LLMRouter` (`complete(tier, system, messages, api_key_override=None, provider_override=None) -> LLMResponse`, `FakeLLM` deterministic test double)
  - `run_analysis(snapshot: PortfolioSnapshot, question: str, mode: Literal["ask", "brief", "audit"] = "ask", history: list[tuple[str, str]] | None = None, api_key_override: str | None = None, provider_override: str | None = None) -> AskResponse`
  - `stream_analysis(...) -> AsyncIterator[dict[str, Any]]`

- [ ] **Step 1: Write failing tests in `tests/test_agents_graph.py` (RED)**

Test using `FakeLLM` + mocked `MarketDataTool`/`WebResearchTool`:
1. `test_supervisor_routes_quick_qa_vs_full_committee_and_weekly_brief`: verifies `"What is my net worth?"` routes via fast path while `mode="brief"` / `"Analyze my portfolio and suggest improvements"` fans out to `PortfolioQuantAgent`, `TaxRebalanceAgent`, and `MarketMacroAgent` before `CriticSynthesizerAgent`.
2. `test_critic_catches_ungrounded_number_and_triggers_single_revision`: configures `FakeLLM` to emit a fabricated number on pass 1 and corrected grounded table on pass 2 — verifies `revisions == 1` and final `AdvisoryBrief` matches deterministic quant outputs.
3. `test_currency_formatting_converts_eur_to_display_currency_while_preserving_inr_tax`: sets `display_currency="INR"` with `fx["INR"]["eur"]` and verifies EUR metrics convert cleanly while India FY `₹1,25,000` stays INR (`Review Focus #4`).
4. `test_api_key_override_routes_to_gemini_and_never_leaks_in_logs_or_response`: passes `api_key_override="AIzaTestSecret1234567890"` and verifies `caplog` and returned `AskResponse` never contain the key (`Review Focus #5`).
5. `test_markdown_tables_follow_answer_svelte_numeric_last_column_contract`: checks generated recommendation/allocation tables end numeric columns with clean numbers.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_agents_graph.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `llm/router.py` and `agents/{state,specialists,critic,graph}.py`**

Build a LangGraph `StateGraph` with:
- `supervisor` node classifying intent (`quick_qa`, `portfolio_health`, `rebalance_tax`, `goal_fire`, `asset_deep_dive`, `weekly_brief`, `full_committee`)
- Parallel specialist nodes (`portfolio_quant`, `tax_rebalance`, `market_macro`) executing deterministic quant/connector tools first and passing exact JSON findings to the LLM tier
- `critic_synthesizer` node verifying grounding (`as_of` dates, incomplete-history flags, no hallucinated values, prompt-injection defense), enforcing at most 1 revision loop, formatting EUR→`display_currency` when requested, and emitting `AskResponse` (`answer`, `structured_brief`, `tools_called`, `model`, `input_tokens`, `output_tokens`, `status`, `trace`).

- [ ] **Step 4: Run tests, lint, and mypy**

Run: `uv run pytest tests/test_agents_graph.py -v && uv run ruff check src tests && uv run mypy src`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/financial_analyst/llm/ src/financial_analyst/agents/ tests/test_agents_graph.py
git commit -m "feat: implement multi-provider LLM router and LangGraph multi-agent orchestrator"
```

---

### Task 6: FastAPI Service (`/health`, `/v1/ask`, `/v1/ask/stream`, `/v1/analyze/portfolio`) & CLI (`Financial-Analyst-Agent`)

**Files:**
- Create: `src/financial_analyst/api/__init__.py`
- Create: `src/financial_analyst/api/app.py`
- Create: `src/financial_analyst/api/routes.py`
- Create: `src/financial_analyst/cli.py`
- Modify: `financial_agent.py` (turn into clean backwards-compatible CLI wrapper invoking `financial_analyst`)
- Create: `tests/test_api.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Consumes: `agents/graph.py`, `quant/*`, `schemas/*`, `config.py`
- Produces:
  - `financial_analyst.api.app.create_app() -> FastAPI`
  - Endpoints: `GET /health`, `POST /v1/ask`, `POST /v1/ask/stream`, `POST /v1/analyze/portfolio`
  - CLI `analyst` (`ask`, `audit`, `serve`)

- [ ] **Step 1: Write failing tests in `tests/test_api.py` and `tests/test_cli.py` (RED)**

Test via `fastapi.testclient.TestClient` and CLI entrypoint:
- `GET /health` returns `{status: "ok", llm_configured: bool, provider: str, model: str}`
- `POST /v1/ask` accepts `{question, mode, history, snapshot}` + optional `X-LLM-Api-Key` header and returns `AskResponse` (and redacts `X-LLM-Api-Key` from logs)
- `POST /v1/ask/stream` returns `text/event-stream` events (`node_start`, `node_end`, `final`)
- `POST /v1/analyze/portfolio` returns `FullQuantAnalysis` + `AdvisoryBrief`
- `analyst audit --snapshot <path>` prints executive summary & recommendations cleanly.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_api.py tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `api/app.py`, `api/routes.py`, `cli.py`, and update `financial_agent.py`**

Ensure `uvicorn` factory `financial_analyst.api.app:create_app`, custom exception handlers (never echoing secret headers), and clean CLI formatting via `argparse`.

- [ ] **Step 4: Run tests, lint, and mypy**

Run: `uv run pytest tests/test_api.py tests/test_cli.py -v && uv run ruff check src tests financial_agent.py && uv run mypy src`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/financial_analyst/api/ src/financial_analyst/cli.py financial_agent.py tests/test_api.py tests/test_cli.py
git commit -m "feat: add FastAPI multi-agent server, SSE streaming, and analyst CLI"
```

---

### Task 7: Upgraded Streamlit Workbench, Packaging & Docs (`Financial-Analyst-Agent`)

**Files:**
- Modify: `playground.py`
- Modify: `requirements.txt`
- Modify: `README.md`
- Create: `Dockerfile` (hardened non-root runtime for Sangam compose profile)
- Create: `tests/test_workbench.py`

**Interfaces:**
- Consumes: `financial_analyst` package (`quant/*`, `agents/graph.py`, `tests/fixtures/sangam_snapshot.py`)

- [ ] **Step 1: Write failing test `tests/test_workbench.py` (RED)**

Test:
1. `playground.py` imports cleanly without `phidata` or `re.sub(r"[^a-zA-Z0-9 ]", ...)` punctuation stripping (`BRK.B` and JSON/CSV queries preserved).
2. Helper functions in `playground.py` (e.g., `prepare_dashboard_data(snapshot)`) compute risk, rebalance, tax harvest, and Monte Carlo panels cleanly on `build_demo_snapshot()`.

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_workbench.py -v`
Expected: FAIL (`phidata` import / missing `prepare_dashboard_data`)

- [ ] **Step 3: Rewrite `playground.py`, update `requirements.txt`, `README.md`, and add `Dockerfile`**

Build multi-tab Streamlit workbench (`Executive Brief`, `Risk & Correlation`, `Rebalance & Tax Harvest`, `FIRE Monte Carlo`, `Multi-Agent Chat`) supporting Sangam JSON snapshot upload, demo snapshot, or live `ANALYST_URL` / local engine, with Plotly visualizations and zero punctuation-stripping bug.

- [ ] **Step 4: Run full `Financial-Analyst-Agent` test suite, ruff, and mypy**

Run: `uv run pytest -v && uv run ruff check src tests playground.py financial_agent.py && uv run mypy src`
Expected: ALL PASS, 0 lint/type errors.

- [ ] **Step 5: Commit**

```bash
git add playground.py requirements.txt README.md Dockerfile tests/test_workbench.py
git commit -m "feat: upgrade Streamlit portfolio workbench, Dockerfile, and documentation"
```

---

### Task 8: Sangam Read-Only Snapshot Builder & Assistant Bridge (`Sangam`)

**Files:**
- Create: `/Users/anandhu/projects/Sangam/backend/sangam/assistant/snapshot.py`
- Modify: `/Users/anandhu/projects/Sangam/backend/sangam/core/config.py`
- Modify: `/Users/anandhu/projects/Sangam/backend/sangam/assistant/runner.py`
- Modify: `/Users/anandhu/projects/Sangam/backend/sangam/api/assistant.py`
- Create: `/Users/anandhu/projects/Sangam/backend/tests/test_analyst_bridge.py`

**Interfaces:**
- Consumes: `Sangam` analytics (`overview`, `holdings_data`, `performance`, `lookthrough.report`, `rebalance`, `tax.report`, `income_report`, `engine.run`, `Goal`, `Sip`, `Alert`, `PriceBook`)
- Produces:
  - `sangam.assistant.snapshot.build_snapshot(db: Db) -> dict[str, Any]` (canonical EUR before `display.apply()`, read-only, zero secrets/account numbers)
  - `sangam.assistant.runner.ask_analyst(...) -> Result` and `analyst_health(url: str) -> dict[str, Any] | None`

- [ ] **Step 1: Write failing tests in `/Users/anandhu/projects/Sangam/backend/tests/test_analyst_bridge.py` (RED)**

Test (mocking `httpx` client — zero real network):
1. `test_build_snapshot_uses_canonical_eur_even_when_display_currency_is_inr_and_omits_secrets`: sets display currency to INR, verifies `snapshot["display_currency"] == "INR"` while `snapshot["overview"]["total_eur"]` stays EUR, `open_lots` excludes unreconciled assets, and zero keys/passwords/account numbers appear anywhere in JSON (`Review Focus #2, #4, #5`).
2. `test_ask_delegates_to_analyst_sidecar_when_configured_and_logs_agent_run`: sets `SANGAM_ANALYST_URL=http://analyst:8001`, verifies payload contains `snapshot` + `history` + `question`, `X-LLM-Api-Key` header is passed in memory if Google key is saved (and works without Google key when sidecar `/health` reports `llm_configured=True`), and `AgentRun` records `lookups` and tokens.
3. `test_analyst_failure_raises_502_with_no_silent_fallback_to_google`: simulates sidecar `500`/timeout when `SANGAM_ANALYST_URL` is set and a Google key is also stored — verifies `502` is returned and `runner.make_client` (Google) is NEVER called.
4. `test_when_analyst_url_unset_existing_behavior_unchanged`: confirms default behavior still returns `409 not_configured` without a Google key.

- [ ] **Step 2: Run Sangam assistant + bridge tests to verify RED**

Run: check how Sangam's pytest runs locally or via `docker compose --profile test run --rm test pytest tests/test_analyst_bridge.py tests/test_assistant.py` (try local venv/uv first if available, else Docker test profile).
Expected: FAIL (`ModuleNotFoundError: No module named 'sangam.assistant.snapshot'`)

- [ ] **Step 3: Implement `snapshot.py`, `config.py`, `runner.py`, and `api/assistant.py` in `Sangam`**

Ensure:
- `build_snapshot(db)` runs inside `SET TRANSACTION READ ONLY` and calls `holdings_data`, `overview`, `performance`, `lookthrough.report`, `rebalance`, `tax_service.report` (`calendar` + `india_fy`), `income_report`, `engine.run` (for reconciled `open_lots`), `PriceHistory` (last 365 days), `Goal`, `Sip`, `Alert`, and up to 100 recent `Transaction` rows (no `raw` JSONB payloads!).
- `api/assistant.py` `GET /api/assistant` returns `analyst_mode: bool`, `configured`, `model`, etc., while preserving all existing fields for `test_assistant.py`.
- `runner.py` uses `httpx.Client(timeout=cfg.analyst_timeout_seconds)` to call `/v1/ask` and `/health`, raising `AssistantError("unreachable" | "api_error")` on failure without leaking headers in logs.

- [ ] **Step 4: Run `Sangam` backend tests, `ruff`, and `mypy`**

Run: `Sangam` `pytest tests/test_analyst_bridge.py tests/test_assistant.py` + `ruff check .` + `mypy sangam`
Expected: PASS, 0 lint/mypy errors.

- [ ] **Step 5: Commit in `Sangam`**

```bash
git add backend/sangam/assistant/snapshot.py backend/sangam/core/config.py backend/sangam/assistant/runner.py backend/sangam/api/assistant.py backend/tests/test_analyst_bridge.py
git commit -m "feat: add read-only portfolio snapshot builder and multi-agent analyst bridge"
```

---

### Task 9: Sangam `compose.yml` Sidecar & Frontend `AskPalette` / `AssistantCard` Polish (`Sangam`)

**Files:**
- Modify: `/Users/anandhu/projects/Sangam/compose.yml`
- Modify: `/Users/anandhu/projects/Sangam/frontend/src/screens/AskPalette.svelte`
- Modify: `/Users/anandhu/projects/Sangam/frontend/src/screens/AssistantCard.svelte`

**Interfaces:**
- Consumes: `GET /api/assistant` (`analyst_mode`, `configured`, `model`), `POST /api/assistant/ask` (`lookups` tool IDs)

- [ ] **Step 1: Update `compose.yml` with hardened `analyst` profile service**

Add `analyst` service (`profiles: [analyst]`, `build: { context: ${SANGAM_ANALYST_CONTEXT:-../Financial-Analyst-Agent} }`, `networks: [edge, egress]`, `read_only: true`, `tmpfs: [/tmp]`, `cap_drop: [ALL]`, `security_opt: ["no-new-privileges:true"]`, `environment` for `ANALYST_HOST=0.0.0.0`, `ANALYST_PORT=8001`). Do NOT attach `data` network. Pass `SANGAM_ANALYST_URL: ${SANGAM_ANALYST_URL:-}` to `api`.

- [ ] **Step 2: Update `AskPalette.svelte` and `AssistantCard.svelte`**

Extend `looked` / `lookupNames` maps with friendly labels (`quant_risk: 'risk & correlation'`, `rebalance_plan: 'rebalance plan'`, `tax_optimizer: 'tax harvest'`, `goals_monte_carlo: 'FIRE simulation'`, `lookthrough_xray: 'fund X-ray'`, `market_data: 'market data'`, `web_research: 'web news'`, `critic_review: 'verification'`) and display `"Multi-Agent Analyst connected"` status in `AssistantCard.svelte` when `st?.analyst_mode` is true (allowing `Ctrl+K` without requiring a Sangam-side Google key when `st.configured` is true).

- [ ] **Step 3: Run frontend checks & full verification across both repos**

Run:
1. In `Sangam/frontend`: `npm run check && npm run test:contrast && npm run build`
2. In `Sangam`: `ruff check . && mypy sangam` and backend `pytest`
3. In `Financial-Analyst-Agent`: `uv run pytest -v && uv run ruff check src tests playground.py financial_agent.py && uv run mypy src`
Expected: ALL PASS without errors.

- [ ] **Step 4: Commit in `Sangam` (staging ONLY our modified files, preserving `app.css` and `Shell.svelte`)**

```bash
git add compose.yml frontend/src/screens/AskPalette.svelte frontend/src/screens/AssistantCard.svelte
git commit -m "feat: wire multi-agent analyst sidecar and palette labels in Sangam"
```
