"""Tests for the upgraded Streamlit Portfolio Intelligence Workbench (`playground.py`)."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from financial_analyst.connectors import MarketDataTool, WebResearchTool, build_demo_snapshot
from financial_analyst.llm.router import FakeLLM
from financial_analyst.schemas.advisory import AdvisoryBrief, AskResponse
from financial_analyst.schemas.analysis import (
    MonteCarloResult,
    MoverItem,
    RebalancePlan,
    RiskMetrics,
    TaxHarvestReport,
)


@pytest.fixture(autouse=True)
def _mock_offline_connectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent real network calls to Yahoo Finance and DuckDuckGo during workbench tests."""
    monkeypatch.setattr(
        MarketDataTool,
        "fetch_quote_and_fundamentals",
        lambda self, symbol: {
            "symbol": symbol,
            "short_name": f"{symbol} Mock",
            "currency": "EUR",
            "price": 120.0,
            "source": "yfinance",
            "cached": False,
        },
    )
    monkeypatch.setattr(
        MarketDataTool,
        "fetch_history",
        lambda self, symbol, period="1mo", **kwargs: [],
    )
    monkeypatch.setattr(
        WebResearchTool,
        "search_news",
        lambda self, query, max_results=5: [
            {
                "title": "Offline mock headline",
                "url": "https://example.com/mock",
                "snippet": (
                    "[UNTRUSTED_EXTERNAL_TEXT] Mock news summary. [/UNTRUSTED_EXTERNAL_TEXT]"
                ),
                "source": "MockNews",
                "date": "2026-11-25",
                "untrusted": True,
            }
        ],
    )
    monkeypatch.setattr(
        WebResearchTool,
        "search_web",
        lambda self, query, max_results=5: [],
    )

    def _no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Real network connector must not be called in workbench tests")

    monkeypatch.setattr("yfinance.Ticker", _no_network)
    monkeypatch.setattr("duckduckgo_search.DDGS", _no_network)


def test_playground_imports_cleanly_without_phidata_or_legacy_sanitization() -> None:
    """playground.py imports cleanly, has no phidata/tests imports, and drops legacy regex."""
    import playground

    source = Path(playground.__file__).read_text(encoding="utf-8")
    assert "phi." not in source
    assert "phidata" not in source
    assert "from tests" not in source
    assert "import tests" not in source
    assert 'r"[^a-zA-Z0-9 ]"' not in source
    assert "r'[^a-zA-Z0-9 ]'" not in source
    assert not any(name == "phi" or name.startswith("phi.") for name in sys.modules)


def test_sanitize_chat_query_preserves_tickers_percentages_json_and_csv() -> None:
    """sanitize_chat_query keeps financial punctuation while removing ASCII control bytes."""
    import playground

    assert playground.sanitize_chat_query("Compare BRK.B vs $AAPL at 12.5%?") == (
        "Compare BRK.B vs $AAPL at 12.5%?"
    )

    json_query = '{"ticker": "BRK.B", "target_pct": 12.5, "currency": "€"}'
    assert playground.sanitize_chat_query(json_query) == json_query

    csv_query = "VWCE,18000.00,40.0%\nIS3N,3000.00,-13.04%"
    assert playground.sanitize_chat_query(csv_query) == csv_query

    noisy = "\x00Analyze\x07 BRK.B + ₹1.25L\x1f headroom\x7f"
    assert playground.sanitize_chat_query(noisy) == "Analyze BRK.B + ₹1.25L headroom"
    assert playground.sanitize_chat_query("\x00\x07  \t ") == ""


def test_prepare_dashboard_data_computes_all_quant_and_brief_panels() -> None:
    """prepare_dashboard_data computes risk, movers, rebalance, tax, MC, and brief."""
    import playground

    snapshot = build_demo_snapshot()
    data = playground.prepare_dashboard_data(snapshot, add_eur=Decimal("1000.00"), seed=42)

    assert isinstance(data, playground.DashboardData)
    assert isinstance(data.risk, RiskMetrics)
    assert data.risk.observations > 0
    assert data.risk.hhi > 0.0
    assert data.risk.correlation_matrix

    assert data.movers
    assert all(isinstance(item, MoverItem) for item in data.movers)

    assert isinstance(data.rebalance, RebalancePlan)
    assert data.rebalance.add_eur == Decimal("1000.00")
    assert sum(
        (alloc.amount_eur for alloc in data.rebalance.new_cash_allocations),
        Decimal("0.00"),
    ) == Decimal("1000.00")

    assert isinstance(data.tax, TaxHarvestReport)
    assert data.tax.india_fy.ltcg_exemption_inr == Decimal("125000.00")
    assert data.tax.eur_bucket.loss_harvest_candidates

    assert len(data.monte_carlo) == 2
    assert all(isinstance(mc, MonteCarloResult) for mc in data.monte_carlo)
    for mc in data.monte_carlo:
        assert mc.p10_eur <= mc.p50_eur <= mc.p90_eur
        assert mc.required_monthly_contribution_80pct >= Decimal("0.00")

    assert isinstance(data.brief, AdvisoryBrief)
    assert data.brief.headline
    assert data.brief.recommendations


def test_execute_workbench_chat_local_and_remote_modes() -> None:
    """Workbench chat supports local FakeLLM and remote ANALYST_API_URL without key leaks."""
    import playground

    snapshot = build_demo_snapshot()
    fake = FakeLLM(["Portfolio summary as of 2026-11-25: BRK.B is not held; total 45000.00 EUR."])
    local_resp = playground.execute_workbench_chat(
        snapshot=snapshot,
        question="How does BRK.B compare at 12.5%?",
        mode="ask",
        add_eur=Decimal("500.00"),
        provider_override="fake",
        fake_llm=fake,
    )
    assert isinstance(local_resp, AskResponse)
    assert local_resp.status in {"ok", "partial"}
    assert "BRK.B" in str(fake.calls[-1]["messages"])

    captured: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=AskResponse(
                answer="Remote answer for BRK.B as of 2026-11-25.",
                model="gemini-2.5-flash",
                status="ok",
            ).model_dump(mode="json"),
        )

    transport = httpx.MockTransport(_handler)
    secret_key = "test-ephemeral-secret-key"
    remote_resp = playground.execute_workbench_chat(
        snapshot=snapshot,
        question="Analyze BRK.B exposure",
        mode="brief",
        add_eur=Decimal("250.00"),
        analyst_api_url="http://analyst:8001",
        provider_override="google",
        api_key_override=secret_key,
        http_transport=transport,
    )
    assert isinstance(remote_resp, AskResponse)
    assert remote_resp.status == "ok"
    assert captured["url"] == "http://analyst:8001/v1/ask"
    assert captured["headers"].get("x-llm-api-key") == secret_key
    assert captured["headers"].get("x-llm-provider") == "google"
    assert "BRK.B" in captured["body"]["question"]
    assert secret_key not in remote_resp.model_dump_json()


def test_render_executive_tab_handles_empty_recommendations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_render_executive_tab skips st.dataframe when brief.recommendations is empty."""
    import streamlit as st

    import playground

    snapshot = build_demo_snapshot()
    data = playground.prepare_dashboard_data(snapshot, add_eur=Decimal("0.00"), seed=42)
    from dataclasses import replace

    empty_brief = data.brief.model_copy(update={"recommendations": []})
    empty_data = replace(data, brief=empty_brief)

    class _DummyCol:
        def __enter__(self) -> _DummyCol:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def metric(self, *args: Any, **kwargs: Any) -> None:
            return None

    dataframe_calls: list[Any] = []
    monkeypatch.setattr(st, "subheader", lambda *a, **kw: None)
    monkeypatch.setattr(st, "caption", lambda *a, **kw: None)
    monkeypatch.setattr(st, "columns", lambda n: [_DummyCol() for _ in range(n)])
    monkeypatch.setattr(st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(st, "plotly_chart", lambda *a, **kw: None)
    monkeypatch.setattr(st, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(st, "info", lambda *a, **kw: None)
    monkeypatch.setattr(st, "dataframe", lambda df, **kw: dataframe_calls.append(df))

    playground._render_executive_tab(empty_data)
    # Only the 7-Day Movers dataframe is rendered; empty recommendations dataframe is skipped.
    assert len(dataframe_calls) == 1
    assert "Asset" in dataframe_calls[0].columns


def test_render_chat_tab_scrubs_api_key_from_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_render_chat_tab scrubs api_key_input before passing exceptions to st.error."""
    import streamlit as st

    import playground

    secret = "sk-workbench-secret-999"
    errors: list[str] = []

    class _DummyCtx:
        def __enter__(self) -> _DummyCtx:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(st, "subheader", lambda *a, **kw: None)
    monkeypatch.setattr(st, "selectbox", lambda *a, **kw: "ask")
    monkeypatch.setattr(st, "session_state", {"workbench_chat_history": []})
    monkeypatch.setattr(st, "chat_message", lambda role: _DummyCtx())
    monkeypatch.setattr(st, "chat_input", lambda *a, **kw: "Analyze portfolio")
    monkeypatch.setattr(st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(st, "spinner", lambda *a, **kw: _DummyCtx())
    monkeypatch.setattr(st, "error", lambda msg: errors.append(str(msg)))

    def _boom(**kwargs: Any) -> Any:
        raise RuntimeError(f"upstream rejected {secret}")

    monkeypatch.setattr(playground, "execute_workbench_chat", _boom)

    playground._render_chat_tab(
        snapshot=build_demo_snapshot(),
        add_eur=Decimal("0.00"),
        analyst_api_url="",
        provider_choice="openai",
        api_key_input=secret,
    )

    assert len(errors) == 1
    assert secret not in errors[0]
    assert "[REDACTED]" in errors[0]


def test_workbench_pairs_role_history_validates_api_url_and_runs_apptest() -> None:
    """Workbench pairs role-history into Q&A tuples, validates API URLs, and renders via AppTest."""
    from streamlit.testing.v1 import AppTest

    import playground

    snapshot = build_demo_snapshot()
    fake = FakeLLM(["As of 2026-11-25, total is 45000.00 EUR."])
    playground.execute_workbench_chat(
        snapshot=snapshot,
        question="What about VWCE?",
        history=[
            ("user", "What is my net worth?"),
            ("assistant", "45000.00 EUR."),
        ],
        provider_override="fake",
        fake_llm=fake,
    )
    sent_messages = fake.calls[-1]["messages"]
    assert sent_messages[0] == {"role": "user", "content": "What is my net worth?"}
    assert sent_messages[1] == {"role": "assistant", "content": "45000.00 EUR."}

    with pytest.raises(ValueError, match="credentials"):
        playground.execute_workbench_chat(
            snapshot=snapshot,
            question="Check portfolio",
            analyst_api_url="http://user:pass@127.0.0.1:8001",
            provider_override="fake",
            fake_llm=fake,
        )

    at = AppTest.from_file(playground.__file__).run(timeout=30)
    assert not at.exception
    assert len(at.tabs) == 5

    data = playground.prepare_dashboard_data(snapshot, add_eur=Decimal("1000.00"))
    assert len(data.benchmarks.comparisons) == 2
    assert len(data.scenarios) == 4
    assert "debt" in data.screener.underweight_classes

    # Non-EUR display_currency converts tables/charts in tabs without modifying canonical quant.
    inr_snap = snapshot.model_copy(update={"display_currency": "INR"})
    inr_data = playground.prepare_dashboard_data(inr_snap, add_eur=Decimal("1000.00"))
    assert inr_data.brief.display_currency == "INR"
    fig_nw = playground._build_net_worth_figure(inr_snap)
    assert "INR" in str(fig_nw.layout.title.text)
    fig_mc = playground._build_monte_carlo_figure(inr_data.monte_carlo, inr_snap)
    assert "INR" in str(fig_mc.layout.title.text)



