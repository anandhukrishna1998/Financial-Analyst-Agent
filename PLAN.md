# Financial-Analyst-Agent Roadmap & Status

## Completed

1. **Core Multi-Agent Platform (`docs/superpowers/plans/2026-11-25-multi-agent-sangam-plan.md`)**
   - Canonical EUR `PortfolioSnapshot` & Sangam payload normalizer (`schemas/`, `connectors/sangam_client.py`)
   - Deterministic quant engines (`risk.py`, `rebalance.py`, `tax_optimizer.py`, `monte_carlo.py`)
   - Multi-provider `LLMRouter` (`google`, `groq`, `openai`, `fake`) & LangGraph 5/6-node `StateGraph` (`agents/`)
   - Read-only FastAPI service (`api/`), `analyst` CLI (`cli.py`), 5-tab Streamlit workbench (`playground.py`), hardened non-root `Dockerfile`
2. **Security Audit, Cleanup & CI (`2612171`, `cb3ea9b`)**
   - Pre-redaction secret-echo critic check, full response/CLI/SSE secret scrubbing, fail-closed FX conversion, expanded `[UNTRUSTED_EXTERNAL_TEXT]` wrapping, multi-turn Q&A history pairing, word-boundary routing
   - GitHub Actions CI (`.github/workflows/ci.yml`) for Ruff, strict Mypy, Pytest, and Docker non-root smoke test
3. **Tier 1 Agent & Quant Upgrades (`b38a07c`)**
   - What-if reallocation & stress-test engine (`quant/scenarios.py`, `POST /v1/scenarios/run`)
   - Benchmark excess-return & factor alpha/beta engine (`quant/benchmarks.py`)
   - Underweight-bucket EUR UCITS / India NSE ETF screener (`quant/screener.py`)
   - `BullBearThesisAgent` node (`agents/specialists.py`, `agents/graph.py`)
4. **Agent Workspace Customizations (`.agents/skills/`)**
   - Repo-level `AGENTS.md` and per-agent `SKILL.md` runbooks for all 6 graph nodes

## Next (Optional Phases)

- **Tier 2 — Ecosystem & Memory:**
  - Read-only MCP server (`analyst mcp`) exposing quant, scenario, tax, and market tools
  - Persistent decision/constraint checkpointer (SQLite) & proactive portfolio surveillance (`/v1/surveillance/check`)
  - Hierarchical Risk Parity (HRP) optimization alongside fixed target allocations
- **Sangam Sidecar Wiring (when ready):**
  - Run Financial Analyst on port `8001` in Sangam `compose.yml` and proxy Ctrl+K chat to `/v1/ask` or `/v1/ask/stream`
