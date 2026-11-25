# Multi-Agent Financial Analyst & Sangam Integration Design

**Date:** 2026-11-25  
**Repositories:**
- Primary: `/Users/anandhu/projects/Financial-Analyst-Agent`
- Bridge Target: `/Users/anandhu/projects/Sangam`

---

## 1. Intent & Why

Transform `Financial-Analyst-Agent` from two stateless `phidata` prototypes ([financial_agent.py](file:///Users/anandhu/projects/Financial-Analyst-Agent/financial_agent.py), [playground.py](file:///Users/anandhu/projects/Financial-Analyst-Agent/playground.py)) into an institutional-grade **Multi-Agent Portfolio Intelligence & Financial Advisory Platform** built on **LangGraph + Pydantic v2**, and plug it directly into **Sangam** so Sangam's `Ctrl+K` Ask Assistant and Weekly Brief deliver deep portfolio analysis, quantitative risk diagnostics, tax/rebalancing optimization, FIRE Monte Carlo projections, and live market research.

### Why this architecture
Sangam already solves read-only multi-broker custody aggregation (IBKR, Upstox, Binance), FIFO lot accounting, FX/price attribution, X-ray look-through, tax reporting, and 2FA-secured local UX. Its built-in assistant ([assistant/runner.py](file:///Users/anandhu/projects/Sangam/backend/sangam/assistant/runner.py)) is a single-agent Gemini loop limited to 6 basic read-only lookups and zero quantitative math or live market intelligence. Meanwhile, Sangam's `api` container deliberately minimizes dependencies and avoids external market-data egress.

By upgrading `Financial-Analyst-Agent` into a dedicated **LangGraph multi-agent sidecar service** with a **thin read-only Sangam bridge**, Sangam keeps its hardened security posture (`db` stays isolated on the internal `data` network; `analyst` never touches Postgres or broker secrets), while `Ctrl+K` inside Sangam gains a full Investment Committee brain.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Modern Multi-Agent Orchestrator**: Replace legacy `phidata` with **LangGraph** (`StateGraph` with supervisor routing, parallel specialist fan-out/fan-in, critique/verification loop, and SSE streaming) + **Pydantic v2** structured schemas + multi-provider LLM support (Google Gemini via `google-genai`, Groq, OpenAI, plus deterministic `FakeLLM` for offline tests).
2. **Full Sangam Portfolio Coverage**: Analyze all Sangam domains: Overview, Holdings, TWR/XIRR Performance, X-Ray Look-Through & Fund Overlap, Rebalance Targets/Drift, FIRE & Target Goals, Tax Reports & Open Lots (Calendar EUR & India FY ₹1.25L LTCG exemption), Income/Dividends, SIPs, Alerts, and Transactions.
3. **Deterministic Quantitative Finance Engine**: Compute Sharpe, Sortino, annualized volatility, max drawdown, Calmar ratio, historical VaR/CVaR (95%), HHI & top-N concentration, effective number of bets, pairwise correlation matrix, diversification ratio, drift/new-cash rebalancing, LTCG/STCG harvesting headroom, and Monte Carlo FIRE goal simulations in pure Python (`Decimal` / `numpy` / `pandas`)—never via LLM arithmetic.
4. **Live Market & Macro Intelligence**: Enrich Sangam holdings with `yfinance` fundamentals, valuations, betas, dividend yields, and benchmark comparisons (`^NSEI`, `BTC-USD`, `URTH`, `IWDA.AS`), plus `ddgs` (DuckDuckGo) news/catalysts with prompt-injection boundaries and source citations.
5. **Direct Sangam `Ctrl+K` Integration**: Wire Sangam's `POST /api/assistant/ask` and `POST /api/assistant/brief` to delegate to `Financial-Analyst-Agent` when `SANGAM_ANALYST_URL` is configured, returning markdown+tables formatted for Sangam's [Answer.svelte](file:///Users/anandhu/projects/Sangam/frontend/src/screens/Answer.svelte) (including numeric last columns for inline bars) while preserving Sangam's 60-day `AgentRun` history, daily cap, and 2FA sessions.
6. **Standalone Workbench & CLI**: Provide an upgraded FastAPI server (`127.0.0.1:8001`), CLI (`analyst`), and upgraded Streamlit Portfolio Workbench (`playground.py`) supporting live Sangam snapshots, exported JSON/CSV files, or a realistic multi-broker demo portfolio.
7. **Rigorous SDLC & Verification**: `uv`-managed `pyproject.toml`, `src/financial_analyst/` package layout, `ruff`, strict `mypy`, and comprehensive `pytest` suites in both repositories (mocked for zero network calls in CI).

### Non-Goals
- Executing trades, placing orders, modifying broker state, or writing back to Sangam's database (goals, targets, credentials, or transactions).
- Bypassing Sangam's 2FA authentication, exposing Sangam beyond localhost/Tailscale, or storing Sangam's API keys/secrets inside `Financial-Analyst-Agent`.
- Providing licensed/regulated financial or tax advice (all recommendations are framed as analytical decision-support with explicit assumptions, dates, and uncertainty).

### Anti-Goals
- Allowing LLMs to invent or mentally calculate portfolio numbers, tax liabilities, or returns.
- Weakening Sangam's network isolation (`analyst` sidecar must never be placed on Sangam's `data` PostgreSQL network).
- Breaking Sangam's existing uncommitted WIP (`frontend/src/app.css`, `frontend/src/screens/Shell.svelte`) or existing `test_assistant.py` behavior when `SANGAM_ANALYST_URL` is unset.

---

## 3. Global Constraints

- **Python Runtime (`Financial-Analyst-Agent`)**: `>=3.12,<3.14` managed via `uv` (`uv.lock` / `pyproject.toml`).
- **Python Runtime (`Sangam`)**: `>=3.13,<3.14` (`ruff` line-length 110, `mypy --strict`, `pytest` via `Sangam/backend`).
- **Read-Only Guarantee**: Zero write/trade/mutation tools in either codebase; Sangam snapshot builder executes inside `SET TRANSACTION READ ONLY`.
- **Secret Isolation**: Sangam never transmits `master_key`, broker API keys, TOTP secrets, session tokens, or account numbers. Optional per-request LLM API key forwarding from Sangam uses an HTTP header (`X-LLM-Api-Key`) strictly in memory, redacted from all logs, never persisted.
- **Data Freshness & Attribution**: Every metric and recommendation cites its `as_of` date and data source; incomplete broker history in Sangam (`cost_status != "ok"` or `complete == False`) is explicitly flagged rather than silently estimated.
- **Prompt Injection Defense**: All broker instrument names, alert text, and web search snippets are treated as untrusted data; system prompts and validators reject tool outputs attempting instruction override.

---

## 4. Approaches Considered

1. **Approach 1 (Selected): Standalone Multi-Agent FastAPI + LangGraph Service + Sangam Read-Only Bridge**
   - `Financial-Analyst-Agent` runs as an independent Python package & FastAPI sidecar (`127.0.0.1:8001` or Docker `analyst` service on `edge` + `egress`), while Sangam adds a lightweight read-only snapshot builder and delegates `/api/assistant/ask` & `/brief` when `SANGAM_ANALYST_URL` is set.
   - *Trade-off*: Clean separation of concerns and security boundaries (`analyst` never touches Postgres); requires a clean JSON bridge contract between the two repos.
2. **Approach 2 (Rejected): Embedded Library Inside Sangam `api` Container**
   - *Why rejected*: Forces `numpy`, `pandas`, `scipy`, `yfinance`, `ddgs`, and LangGraph into Sangam's hardened `api` image and requires opening external market-data egress from `api`.
3. **Approach 3 (Rejected): MCP Server + External Client Only**
   - *Why rejected*: Adds MCP auth/transport overhead around Sangam's 2FA session model and delays native `Ctrl+K` integration inside Sangam.

---

## 5. System Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Sangam (localhost:8080)                                                   │
│                                                                           │
│  [AskPalette.svelte (Ctrl+K)]                                             │
│         │ POST /api/assistant/ask | /brief                                │
│         ▼                                                                 │
│  [sangam.api.assistant] ──(2FA, CSRF, 50/day cap, AgentRun 60d history)   │
│         │                                                                 │
│         ├── if SANGAM_ANALYST_URL == "" ──► [Built-in Gemini Runner]      │
│         │                                                                 │
│         └── if SANGAM_ANALYST_URL set                                     │
│                │ 1. Build sanitized snapshot (SET TRANSACTION READ ONLY)  │
│                │ 2. POST http://analyst:8001/v1/ask (+ X-LLM-Api-Key hdr) │
└────────────────┼──────────────────────────────────────────────────────────┘
                 │ (Docker `edge` network / 127.0.0.1 loopback)
                 ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Financial-Analyst-Agent (127.0.0.1:8001)                                  │
│                                                                           │
│  [FastAPI API: /health, /v1/ask, /v1/ask/stream, /v1/analyze/portfolio]   │
│         │                                                                 │
│         ▼                                                                 │
│  [LangGraph Multi-Agent Orchestrator]                                     │
│    ├── Supervisor / Intent Router (fast tier)                             │
│    ├── Parallel Specialist Fan-Out:                                       │
│    │     ├── PortfolioQuantAgent  ──► risk.py (Sharpe/VaR/Corr/HHI/X-Ray) │
│    │     ├── TaxRebalanceAgent    ──► rebalance.py, tax_optimizer.py, MC  │
│    │     └── MarketMacroAgent     ──► yfinance + DuckDuckGo (egress)      │
│    └── CriticSynthesizerAgent     ──► Grounding check + AdvisoryBrief     │
│                                                                           │
│  [Standalone Interfaces]                                                  │
│    ├── CLI: `analyst ask | audit | serve`                                 │
│    └── Streamlit Workbench (`playground.py`)                              │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Component & Data Design

### 6.1 Canonical `PortfolioSnapshot` Schema (`financial_analyst.schemas.portfolio`)
A strict Pydantic v2 contract shared by Sangam's snapshot builder and `Financial-Analyst-Agent`:
- `as_of: str | None` (ISO timestamp)
- `display_currency: str` (default `"EUR"` — metadata from Sangam; all `*_eur` fields in the snapshot are canonical EUR, never pre-converted by `display.apply()`)
- `fx: dict[str, dict[str, str]]` (Sangam's EUR FX rates, e.g., `INR`, `USD`, used only when formatting final user-facing prose/tables into `display_currency`)
- `overview`: total EUR, today's change, platform/class/currency allocations
- `net_worth_series`: daily/weekly portfolio EUR series (up to 365 days) for 7-day brief movers and portfolio-level drawdown/volatility
- `holdings`: list of holdings (`asset`, `ticker`, `name`, `kind`, `platform`, `platform_code`, `quantity`, `currency`, `price_native`, `price_eur`, `value_eur`, `cost_eur`, `cost_status`, `gain_eur`, `gain_pct`, `gain_price_eur`, `gain_fx_eur`, `reconciliation_status`)
- `price_history`: per-asset EUR daily close series (up to 365 days) exported from Sangam's `PriceHistory` for holdings with stored history
- `open_lots`: all reconciled open FIFO lots across IBKR, Upstox, and Binance (`platform`, `asset`, `ticker`, `opened`, `held_days`, `quantity`, `cost_eur`, `current_value_eur`, `unrealized_gain_eur`, `cost_native`, `currency`) — only populated where `reconciliation_status in ("ok", "close")`
- `performance`: per-platform & total TWR (`1m`, `3m`, `ytd`, `1y`, `since_start`), benchmarks, XIRR, realized EUR, income total EUR, put_in/taken_out EUR, plus per-platform value series (up to 365 days)
- `lookthrough`: X-ray coverage %, top underlying equities, sector breakdown, country breakdown, fund overlap pairs
- `rebalance`: targets_set flag, class weights vs targets, drift (`gap_pct`), shortfall EUR
- `goals`: target & FIRE goals (`name`, `kind`, `target_eur`, `annual_expenses_eur`, `withdrawal_rate_pct`, `monthly_contribution_eur`, `expected_return_pct`, `target_date`, `progress_pct`, `reach_date`, `on_track`)
- `tax`: calendar EUR summary & India FY INR summary (`stcg`, `ltcg`, `ltcg_exemption_inr`, `ltcg_remaining_headroom_inr`, open-lot summary metadata)
- `income`: YTD/annual dividends, interest, rewards, tax, fees, top paying assets
- `sips`: active/paused Upstox mutual fund SIPs (fund, asset, frequency, amount_inr, next_instalment)
- `alerts`: recent unread/active alerts (severity, kind, title, message, count)
- `recent_transactions`: capped recent transactions (max 100, no raw broker payloads)

### 6.2 Quantitative Engine (`financial_analyst.quant`)
Pure deterministic modules operating on `PortfolioSnapshot` + historical price series (preferring Sangam's `price_history` & `net_worth_series` first so Indian MFs/SGBs/UCITS ETFs work offline and deterministically; falling back to `yfinance` with `.NS`/currency suffix resolution only when Sangam history is absent or in standalone mode, and tagging any unmapped asset as `"insufficient_price_history"`):
1. **`risk.py`**:
   - Portfolio & holding annualized volatility, Sharpe ratio (configurable risk-free rate, default 3.0% EUR), Sortino ratio, max drawdown, Calmar ratio, 95% historical VaR & CVaR.
   - Concentration metrics: Herfindahl-Hirschman Index ($\text{HHI} = \sum w_i^2$), Effective Number of Holdings ($1/\text{HHI}$), single-position max weight, top-3/top-5 weight, broker concentration, currency concentration, and X-ray look-through sector/country concentration.
   - Pairwise asset return correlation matrix & diversification ratio ($\frac{\sum w_i \sigma_i}{\sigma_p}$).
   - 7-day portfolio & holding movers computed from `net_worth_series` and `price_history` for the Weekly Brief.
2. **`rebalance.py`**:
   - Current vs target allocation drift (`gap_pct`).
   - Two actionable plans: (a) **New-Cash Deployment** (zero-sell allocation of `add_eur` to underweight buckets, matching Sangam's rounding-remainder exactness), and (b) **Full Rebalance Trade Schedule** (exact EUR sell/buy deltas per class and concrete candidate holdings, noting tax impact).
3. **`tax_optimizer.py`**:
   - **Jurisdiction-separated buckets** (never silently cross-offsetting India INR rules against EUR broker buckets):
     - **India FY bucket (Upstox INR)**: Uses `open_lots` (`platform == "upstox"`) + India FY ₹1,25,000 LTCG exemption headroom (`>365` days LTCG vs `<=365` days STCG; STCL can offset STCG+LTCG while LTCL offsets LTCG only). Ranks profitable LTCG lots that fit inside unused annual exemption for tax-gain harvesting, ranks loss lots for tax-loss harvesting, and flags profitable lots within `<= 45` days of crossing 365 days.
     - **EUR / Global bucket (IBKR + Binance EUR)**: Uses `open_lots` (`platform in ("ibkr", "binance")`) grouped by holding period (`<=365` vs `>365` days) to identify tax-loss harvesting candidates (`unrealized_gain_eur <= -100` or `<= -5%`) and 45-day holding-period watches, explicitly noting local tax residency rules apply.
4. **`monte_carlo.py`**:
   - Vectorized `numpy` simulation (default 2,000 paths, seeded for reproducibility when `seed` is passed) using expected return & portfolio volatility (estimated from `risk.py` or default 15% equity/blend vol).
   - Outputs `success_probability_pct`, `p10_eur`, `p50_eur`, `p90_eur` at `target_date` (or 10/20/30 years), `median_reach_months`, and `required_monthly_contribution_for_80pct_confidence`.

### 6.3 LangGraph Multi-Agent Workflow (`financial_analyst.agents`)
- **Supervisor (`supervisor.py`)**: Routes each query to an execution plan (`Intent`):
  - `quick_qa`: Fast factual lookup on `snapshot` + single synthesizer pass (low latency for simple `Ctrl+K` questions like "What's my net worth?").
  - `portfolio_health`: Runs `PortfolioQuantAgent` + `CriticSynthesizerAgent`.
  - `rebalance_tax`: Runs `TaxRebalanceAgent` + `PortfolioQuantAgent` + `CriticSynthesizerAgent`.
  - `goal_fire`: Runs `TaxRebalanceAgent` (Monte Carlo) + `PortfolioQuantAgent` + `CriticSynthesizerAgent`.
  - `asset_deep_dive`: Runs `MarketMacroAgent` + `PortfolioQuantAgent` + `CriticSynthesizerAgent`.
  - `weekly_brief` / `full_committee`: Parallel fan-out of **all three** specialists (`PortfolioQuantAgent`, `TaxRebalanceAgent`, `MarketMacroAgent`) → `CriticSynthesizerAgent`.
- **Critic & Grounding Gate (`critic.py`)**:
  - Verifies every cited holding/value exists in tool outputs or `snapshot`, verifies `as_of` dates are present, verifies incomplete-history caveats (`cost_status == "history"` or `complete == False`) are respected, and checks disclaimer framing. If grounding fails, triggers at most 1 revision pass (`max_revisions = 1`).
- **Sangam-Friendly Output & Currency Formatting**:
  - Quant, rebalance, and Monte Carlo math always run in canonical **EUR** (with India FY tax and Upstox SIPs in **INR**).
  - When `snapshot.display_currency != "EUR"` and `snapshot.fx` supplies a valid EUR conversion rate, the final formatter converts EUR values in `answer` / `AdvisoryBrief` into `display_currency` (while keeping India FY tax and SIP figures explicitly labeled in `INR`).
  - `answer`: Concise markdown with a direct answer first, compact markdown tables whose last column uses clean numeric values so Sangam's `Answer.svelte` automatically renders horizontal comparison bars, and clear "Considerations & Suggestions" + "Assumptions & Data Gaps" sections.
  - `structured_brief`: Full `AdvisoryBrief` JSON (recommendations with priority, category, rationale, estimated EUR impact, risks) for `/v1/analyze/portfolio`, CLI, and Streamlit.

### 6.4 Sangam Bridge Details (`/Users/anandhu/projects/Sangam`)
- **New `sangam/assistant/snapshot.py`**:
  - Pure read-only aggregator calling existing Sangam analytics inside `SET TRANSACTION READ ONLY` (`overview`, `holdings_data`, `performance`, `lookthrough.report`, `rebalance`, `tax_service.report` for `calendar` + `india_fy`, `income_report`, `Goal`, `Sip`, `Alert`, recent `Transaction` rows, `PriceHistory` up to 365 days, `net_worth_series` up to 365 days, and reconciled `open_lots` from `engine.run` across all brokers).
  - Calls internal EUR functions **before** `display.apply(...)` so `*_eur` fields are strictly canonical EUR, passing `display_currency` and `fx` as metadata.
- **Updated `sangam/core/config.py`**:
  - `analyst_url: str = ""` (`SANGAM_ANALYST_URL`)
  - `analyst_timeout_seconds: float = 90.0` (`SANGAM_ANALYST_TIMEOUT_SECONDS`)
- **Updated `sangam/assistant/runner.py` & `api/assistant.py`**:
  - When `SANGAM_ANALYST_URL == ""` (default): 100% existing built-in Gemini behavior (requires saved Google key; all existing `test_assistant.py` assertions unchanged).
  - When `SANGAM_ANALYST_URL` is non-empty:
    - `_ask(...)` builds the sanitized `SangamSnapshot`, POSTs `{question, mode, history, snapshot}` to `{analyst_url}/v1/ask`, and logs `tools_called`, `model`, and token counts in `AgentRun`.
    - Key precedence: if Sangam has a saved Google key, Sangam forwards it in memory via `X-LLM-Api-Key` (and `X-LLM-Provider: google`), which tells the sidecar to use Gemini for that request; if Sangam has *no* saved Google key, Sangam checks the sidecar's `/health` (`llm_configured: true`) so sidecars configured with Groq/OpenAI/Gemini keys work seamlessly without duplicating keys in Sangam (`GET /api/assistant` reports `analyst_mode: true`, `configured: true`, and active sidecar model).
    - **No silent fallback**: if `SANGAM_ANALYST_URL` is set and the sidecar is unreachable, times out, or returns an error, Sangam returns `502` (`AssistantError("unreachable" | "api_error")`) rather than silently sending portfolio data to Google.
- **Updated `sangam/compose.yml`**:
  - Add optional `analyst` service (`profiles: [analyst]`, networks `[edge, egress]`, `read_only: true`, `tmpfs: [/tmp]`, `cap_drop: [ALL]`, `security_opt: ["no-new-privileges:true"]`, NO `data` network so it cannot touch PostgreSQL).
- **Updated `sangam/frontend/src/screens/AskPalette.svelte` & `AssistantCard.svelte`**:
  - Extend `looked` / `lookupNames` map with human-friendly names for the multi-agent specialist/tool IDs (`quant_risk`, `rebalance_plan`, `tax_optimizer`, `goals_monte_carlo`, `lookthrough_xray`, `market_data`, `web_research`, `critic_review`) and show sidecar status when `analyst_mode` is active.

---

## 7. Left to the Builder
- Exact internal prompt phrasing for specialist LLM nodes (constrained by the system guardrails and Pydantic output models).
- Exact visual styling and chart library choices (Plotly/Altair/native Streamlit) inside `playground.py`.
- Exact caching TTL values for `yfinance` and DuckDuckGo requests (default 300s in-memory TTL cache).
