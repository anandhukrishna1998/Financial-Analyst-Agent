# Financial Analyst — Multi-Agent Portfolio Intelligence

Read-only LangGraph multi-agent investment committee, deterministic quantitative finance engine, FastAPI service, CLI, and Streamlit Portfolio Intelligence Workbench built to integrate cleanly with **Sangam**.

## Architecture Overview

```text
Sangam Bridge / JSON Snapshot (EUR canonical)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                 LangGraph Supervisor                     │
│  Intent routing: quick Q&A | brief | committee | deepdive│
└───────┬────────────────────┬───────────────────┬─────────┘
        ▼                    ▼                   ▼
 PortfolioQuantAgent   TaxRebalanceAgent   MarketMacroAgent
 (Risk/VaR/Sharpe/HHI) (Rebalance + India  (yfinance + sanitized
 (Benchmarks/Scenarios) FY ₹1.25L/Screener) DuckDuckGo research)
        └────────────────────┬───────────────────┘
                             ▼
                    BullBearThesisAgent
             (Thesis cards + fast deep-dive debate)
                             │
                             ▼
                  CriticSynthesizerAgent
       (Number grounding, currency display, markdown tables,
        completeness disclosures, AdvisoryBrief synthesis)
```

### Core Guarantees
- **Read-Only by Construction:** Zero trade execution, order placement, or broker mutation tools.
- **Deterministic Quant First:** All metrics (Sharpe, Sortino, Max Drawdown, Calmar, VaR/CVaR, HHI, Correlation, Rebalance schedules, India FY ₹1,25,000 LTCG vs EUR TLH, and GBM Monte Carlo) are computed deterministically in `financial_analyst.quant`.
- **Jurisdiction-Isolated Tax Logic:** India FY (INR, Upstox) and EUR bucket (IBKR/Binance) are tracked independently, including 45-day short-term-to-long-term watches and unreconciled lot exclusions.
- **Secret Isolation:** API keys use Pydantic `SecretStr` and per-request headers (`X-LLM-Api-Key`, `X-LLM-Provider`) are never persisted to disk, session state, or logs.

## Sangam Integration

Financial Analyst consumes Sangam's canonical EUR `PortfolioSnapshot` JSON either via:
1. Direct POST payloads to `/v1/ask`, `/v1/ask/stream`, or `/v1/analyze/portfolio`.
2. Read-only HTTP bridge polling (`fetch_snapshot_from_bridge`) against `/api/assistant/snapshot`.
3. Local JSON snapshot files (`load_snapshot_from_file`).

### Hardened Container Runtime (`Dockerfile`)
The included `Dockerfile` builds a non-root `python:3.12-slim` image (`USER 10001:10001`, `HOME=/tmp`) compatible with Sangam's hardened `compose.yml` security profile:
- `read_only: true`
- `tmpfs: [/tmp]`
- `cap_drop: [ALL]`
- `security_opt: [no-new-privileges:true]`

```bash
docker build -t financial-analyst:latest .
docker run --rm -p 8001:8001 --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true financial-analyst:latest
```

## FastAPI Service Endpoints

Start the API server (`uvicorn --factory financial_analyst.api.app:create_app --host 127.0.0.1 --port 8001` or `analyst serve`):

- `GET /health` — Service liveness, active provider, reasoning model, and configuration status.
- `POST /v1/ask` — Run LangGraph portfolio Q&A / brief / audit (`AskRequest` -> `AskResponse`).
- `POST /v1/ask/stream` — Server-Sent Events (`text/event-stream`) emitting `node_update` progress frames and a final `AskResponse` payload.
- `POST /v1/analyze/portfolio` — Combined deterministic `FullQuantAnalysis`, `AdvisoryBrief`, and multi-agent `AskResponse`.
- `POST /v1/scenarios/run` — Run deterministic market/FX stress suites and custom what-if reallocations without requiring LLM credentials.

Optional per-request headers:
- `X-LLM-Provider`: `google` | `groq` | `openai` | `fake`
- `X-LLM-Api-Key`: Ephemeral provider credential (never logged or echoed)

## CLI (`analyst`)

```bash
# Run a portfolio question on the built-in EUR 45,000 demo snapshot or a Sangam JSON export
uv run analyst ask "How concentrated is my portfolio?" --snapshot path/to/snapshot.json --json

# Run a full deterministic quant + multi-agent audit
uv run analyst audit --add-eur 1000 --provider google

# Start the FastAPI server
uv run analyst serve --host 127.0.0.1 --port 8001
```

`financial_agent.py` is preserved as a backwards-compatible CLI wrapper around `financial_analyst.cli`.

## Streamlit Workbench (`playground.py`)

Launch the multi-tab Portfolio Intelligence Workbench:

```bash
uv run streamlit run playground.py
```

Tabs:
1. **Executive Brief** — KPIs, `AdvisoryBrief`, net worth trajectory, asset-class allocation, and 7-day movers.
2. **Risk & Correlation** — Sharpe/Sortino/Calmar/VaR/CVaR/HHI metrics, Plotly correlation heatmap, and broker/currency/sector concentration.
3. **Rebalance & Tax Harvest** — Zero-sell new-cash allocation, full rebalance schedule, India FY ₹1.25L LTCG headroom, EUR TLH, and 45-day ST→LT watch.
4. **FIRE Monte Carlo** — P10/P50/P90 terminal wealth projections and 80%-confidence required monthly contributions.
5. **Multi-Agent Chat** — Interactive committee chat preserving tickers (`BRK.B`, `$AAPL`), percentages, and JSON/CSV queries via local `run_analysis` or remote `ANALYST_API_URL`.

## Development & Verification

```bash
uv sync --group dev
uv run pytest -v
uv run ruff check src tests playground.py financial_agent.py
uv run mypy src tests playground.py
```
