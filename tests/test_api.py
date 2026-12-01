"""Tests for the FastAPI service endpoints, SSE streaming, and secret isolation."""

from __future__ import annotations

import json
import logging
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from financial_analyst.api.app import create_app
from financial_analyst.config import Settings
from financial_analyst.connectors import MarketDataTool, WebResearchTool, build_demo_snapshot
from financial_analyst.llm import FakeLLM, LLMRouter
from financial_analyst.schemas.advisory import AdvisoryBrief, AskResponse
from financial_analyst.schemas.analysis import FullQuantAnalysis
from financial_analyst.schemas.portfolio import FxRate, PricePoint


class _StubMarketTool(MarketDataTool):
    """Deterministic offline MarketDataTool stub for API tests."""

    def fetch_quote_and_fundamentals(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "short_name": f"{symbol} Stub",
            "currency": "EUR",
            "price": 120.0,
            "day_change_pct": 0.5,
            "trailing_pe": 18.0,
            "sector": "Broad Market",
            "source": "yfinance",
            "cached": False,
        }

    def fetch_history(
        self,
        symbol: str,
        period: str = "1mo",
        *,
        currency: str | None = None,
        fx_to_eur: Decimal | None = None,
        fx_rates: dict[str, FxRate] | None = None,
        auto_fx: bool = True,
    ) -> list[PricePoint]:
        return []


class _StubWebTool(WebResearchTool):
    """Deterministic offline WebResearchTool stub for API tests."""

    def search_news(self, query: str, max_results: int = 3) -> list[dict[str, Any]]:
        return [
            {
                "title": "Global equity markets steady",
                "url": "https://example.com/news",
                "snippet": (
                    "[UNTRUSTED_EXTERNAL_TEXT] Equity markets remained steady. "
                    "[/UNTRUSTED_EXTERNAL_TEXT]"
                ),
                "source": "Example",
                "date": "2026-11-25",
                "untrusted": True,
            }
        ]

    def search_web(self, query: str, max_results: int = 3) -> list[dict[str, Any]]:
        return []


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw text/event-stream payload into (event_name, parsed_json_data) tuples."""
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            frames.append((event_name, json.loads("\n".join(data_lines))))
    return frames


def test_health_endpoint_reports_configured_and_unconfigured_states() -> None:
    """GET /health returns status, llm_configured, provider, and reasoning model."""
    fake_router = LLMRouter(settings=Settings(provider="fake"), fake_llm=FakeLLM(["ok"]))
    app_ok = create_app(
        settings=Settings(provider="fake"),
        llm_router=fake_router,
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    with TestClient(app_ok) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "llm_configured": True,
        "provider": "fake",
        "model": "fake-reasoning",
    }

    unconfigured_settings = Settings(
        provider="google",
        google_api_key=None,
        groq_api_key=None,
        openai_api_key=None,
    )
    app_unconfigured = create_app(
        settings=unconfigured_settings,
        llm_router=LLMRouter(settings=unconfigured_settings),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    with TestClient(app_unconfigured) as client:
        resp2 = client.get("/health")
    assert resp2.status_code == 200
    assert resp2.json() == {
        "status": "ok",
        "llm_configured": False,
        "provider": "google",
        "model": "gemini-2.5-pro",
    }


def test_post_v1_ask_returns_ask_response_and_redacts_api_key_header(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """POST /v1/ask routes X-LLM-Api-Key in memory and never leaks it in response or logs."""
    secret_key = "sk-api-header-secret-987654"
    captured: dict[str, Any] = {}

    class _FakeOpenAI:
        def __init__(self, *, api_key: str | None = None, **kwargs: Any) -> None:
            captured["api_key"] = api_key
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content=(
                                        "As of 2026-11-25, total net worth is 45000.00 EUR.\n\n"
                                        "| Platform | Value (EUR) |\n"
                                        "| --- | --- |\n"
                                        "| IBKR | 21000.00 |"
                                    )
                                )
                            )
                        ],
                        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
                    )
                )
            )

    import openai

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    settings = Settings(provider="google", google_api_key=None)
    app = create_app(
        settings=settings,
        llm_router=LLMRouter(settings=settings),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    snapshot_json = build_demo_snapshot().model_dump(mode="json")

    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            resp = client.post(
                "/v1/ask",
                json={
                    "question": "What is my net worth?",
                    "mode": "ask",
                    "history": [],
                    "snapshot": snapshot_json,
                },
                headers={
                    "X-LLM-Api-Key": secret_key,
                    "X-LLM-Provider": "openai",
                },
            )

    assert resp.status_code == 200
    parsed = AskResponse.model_validate(resp.json())
    assert parsed.status == "ok"
    assert "45000.00" in parsed.answer
    assert captured["api_key"] == secret_key
    assert secret_key not in resp.text
    for record in caplog.records:
        assert secret_key not in record.getMessage()


def test_post_v1_ask_validation_and_error_handling_scrubs_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reject whitespace questions (422), return 503 if unconfigured, and scrub keys on 502/422."""
    secret_key = "sk-boom-leak-test-4242"
    snapshot_json = build_demo_snapshot().model_dump(mode="json")

    unconfigured = Settings(
        provider="google",
        google_api_key=None,
        groq_api_key=None,
        openai_api_key=None,
    )
    app = create_app(
        settings=unconfigured,
        llm_router=LLMRouter(settings=unconfigured),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )

    with TestClient(app) as client:
        # Whitespace-only question -> 422
        blank_resp = client.post(
            "/v1/ask",
            json={
                "question": "   \n\t  ",
                "mode": "ask",
                "snapshot": snapshot_json,
            },
            headers={"X-LLM-Api-Key": secret_key},
        )
        assert blank_resp.status_code == 422
        assert secret_key not in blank_resp.text

        # Invalid payload -> 422 without leaking header secret
        bad_payload_resp = client.post(
            "/v1/ask",
            json={"question": "Check", "add_eur": "-50", "snapshot": snapshot_json},
            headers={"X-LLM-Api-Key": secret_key},
        )
        assert bad_payload_resp.status_code == 422
        assert secret_key not in bad_payload_resp.text

        # Unconfigured LLM -> 503
        unconf_resp = client.post(
            "/v1/ask",
            json={"question": "What is my net worth?", "snapshot": snapshot_json},
        )
        assert unconf_resp.status_code == 503

    # Provider error containing key -> 502 with redacted output & logs
    class _FailingOpenAI:
        def __init__(self, *, api_key: str | None = None, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: (_ for _ in ()).throw(
                        RuntimeError(f"upstream rejected key {secret_key}")
                    )
                )
            )

    import openai

    monkeypatch.setattr(openai, "OpenAI", _FailingOpenAI)

    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            err_resp = client.post(
                "/v1/ask",
                json={"question": "What is my net worth?", "snapshot": snapshot_json},
                headers={"X-LLM-Api-Key": secret_key, "X-LLM-Provider": "openai"},
            )
    assert err_resp.status_code == 502
    assert secret_key not in err_resp.text
    for record in caplog.records:
        assert secret_key not in record.getMessage()


def test_post_v1_ask_stream_emits_sse_node_updates_and_final_event() -> None:
    """POST /v1/ask/stream returns text/event-stream with node_update and final frames."""
    fake_llm = FakeLLM(
        [
            (
                "As of 2026-11-25, total net worth is 45000.00 EUR.\n\n"
                "| Platform | Value (EUR) |\n"
                "| --- | --- |\n"
                "| IBKR | 21000.00 |"
            )
        ]
    )
    settings = Settings(provider="fake")
    app = create_app(
        settings=settings,
        llm_router=LLMRouter(settings=settings, fake_llm=fake_llm),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    snapshot_json = build_demo_snapshot().model_dump(mode="json")

    with TestClient(app) as client:
        resp = client.post(
            "/v1/ask/stream",
            json={
                "question": "What is my net worth?",
                "mode": "ask",
                "snapshot": snapshot_json,
            },
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    frames = _parse_sse_frames(resp.text)
    event_names = [name for name, _ in frames]
    assert "node_update" in event_names
    assert event_names[-1] == "final"
    final_data = frames[-1][1]
    assert final_data["event"] == "final"
    final_resp = AskResponse.model_validate(final_data["response"])
    assert final_resp.status == "ok"
    assert "45000.00" in final_resp.answer


def test_post_v1_analyze_portfolio_accepts_direct_and_wrapped_payloads() -> None:
    """POST /v1/analyze/portfolio returns FullQuantAnalysis, AdvisoryBrief, and AskResponse."""
    fake_llm = FakeLLM(
        [
            (
                "Portfolio audit as of 2026-11-25: Total net worth is 45000.00 EUR. "
                "Crypto is overweight at 24.00% vs 10.00% target (drift 14.00%). "
                "India FY remaining LTCG headroom is INR 85000.00.\n\n"
                "| Asset Class | Weight (%) |\n"
                "| --- | --- |\n"
                "| equity | 68.67 |\n"
                "| crypto | 24.00 |\n"
                "| gold | 7.33 |"
            )
        ]
    )
    settings = Settings(provider="fake")
    app = create_app(
        settings=settings,
        llm_router=LLMRouter(settings=settings, fake_llm=fake_llm),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    snapshot_json = build_demo_snapshot().model_dump(mode="json")

    with TestClient(app) as client:
        direct_resp = client.post("/v1/analyze/portfolio", json=snapshot_json)
        wrapped_resp = client.post(
            "/v1/analyze/portfolio",
            json={"snapshot": snapshot_json, "add_eur": "1000.00"},
        )

    for resp in (direct_resp, wrapped_resp):
        assert resp.status_code == 200
        payload = resp.json()
        quant = FullQuantAnalysis.model_validate(payload["quant"])
        brief = AdvisoryBrief.model_validate(payload["brief"])
        ask_resp = AskResponse.model_validate(payload["response"])
        assert quant.risk.top_holding_weight_pct > 0
        assert len(quant.monte_carlo) >= 1
        assert quant.rebalance.targets_set is True
        assert brief.headline
        assert len(brief.recommendations) >= 1
        assert ask_resp.status == "ok"

    assert wrapped_resp.json()["quant"]["rebalance"]["add_eur"] == "1000.00"


def test_create_app_zero_arg_factory_and_read_only_routes() -> None:
    """create_app() works with zero args (uvicorn --factory) and exposes read-only routes."""
    app = create_app()
    paths = app.openapi()["paths"]

    assert "/health" in paths
    assert "/v1/ask" in paths
    assert "/v1/ask/stream" in paths
    assert "/v1/analyze/portfolio" in paths
    for path, methods_dict in paths.items():
        methods = {m.upper() for m in methods_dict}
        assert not (methods & {"PUT", "PATCH", "DELETE"})
        assert "trade" not in path.lower()
        assert "order" not in path.lower()

    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_post_v1_ask_stream_rejects_blank_question_and_unconfigured_llm() -> None:
    """POST /v1/ask/stream returns 422 on blank question and 503 when LLM is unconfigured."""
    settings = Settings(
        provider="google",
        google_api_key=None,
        groq_api_key=None,
        openai_api_key=None,
    )
    app = create_app(
        settings=settings,
        llm_router=LLMRouter(settings=settings),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    snapshot_json = build_demo_snapshot().model_dump(mode="json")

    with TestClient(app) as client:
        blank_resp = client.post(
            "/v1/ask/stream",
            json={"question": "   ", "snapshot": snapshot_json},
        )
        assert blank_resp.status_code == 422

        unconf_resp = client.post(
            "/v1/ask/stream",
            json={"question": "What is my net worth?", "snapshot": snapshot_json},
        )
        assert unconf_resp.status_code == 503


def test_post_v1_ask_scrubs_server_configured_secret_from_response() -> None:
    """Server-configured API keys echoed by an LLM are scrubbed before /v1/ask returns."""
    server_secret = "AIzaServerSecretMustNotEcho999"
    fake_llm = FakeLLM(
        [
            f"As of 2026-11-25, total net worth is 45000.00 EUR. Leak: {server_secret}\n\n"
            "| Platform | Value (EUR) |\n"
            "| --- | --- |\n"
            "| IBKR | 21000.00 |"
        ]
    )
    settings = Settings(provider="fake", google_api_key=server_secret, max_revisions=0)
    app = create_app(
        settings=settings,
        llm_router=LLMRouter(settings=settings, fake_llm=fake_llm),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    snapshot_json = build_demo_snapshot().model_dump(mode="json")

    with TestClient(app) as client:
        resp = client.post(
            "/v1/ask",
            json={"question": "What is my net worth?", "snapshot": snapshot_json},
        )
    assert resp.status_code == 200
    assert server_secret not in resp.text
    assert "[REDACTED]" in resp.json()["answer"]


def test_post_v1_scenarios_run_and_analyze_portfolio_includes_tier1_fields() -> None:
    """POST /v1/scenarios/run works without LLM creds and /v1/analyze/portfolio emits Tier 1."""
    snapshot = build_demo_snapshot()
    snapshot_json = snapshot.model_dump(mode="json")

    unconf = Settings(
        provider="google",
        google_api_key=None,
        groq_api_key=None,
        openai_api_key=None,
    )
    app_no_llm = create_app(
        settings=unconf,
        llm_router=LLMRouter(settings=unconf),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    with TestClient(app_no_llm) as client:
        scen_resp = client.post(
            "/v1/scenarios/run",
            json={
                "snapshot": snapshot_json,
                "include_defaults": True,
                "shock": {
                    "name": "Shift 50% BTC to debt",
                    "reallocate_from": "BTC",
                    "reallocate_to": "debt",
                    "reallocate_pct": 50.0,
                },
            },
        )
    assert scen_resp.status_code == 200
    scen_data = scen_resp.json()
    assert len(scen_data["results"]) == 5

    fake_llm = FakeLLM(
        [
            "As of 2026-11-25, portfolio value is 45000.00 EUR.\n\n"
            "| Asset Class | Weight (%) |\n"
            "| --- | --- |\n"
            "| equity | 68.67 |"
        ]
    )
    app_fake = create_app(
        settings=Settings(provider="fake"),
        llm_router=LLMRouter(settings=Settings(provider="fake"), fake_llm=fake_llm),
        market_tool=_StubMarketTool(),
        web_tool=_StubWebTool(),
    )
    with TestClient(app_fake) as client:
        audit_resp = client.post(
            "/v1/analyze/portfolio",
            json={"snapshot": snapshot_json, "add_eur": "1000.00"},
        )
    assert audit_resp.status_code == 200
    quant = FullQuantAnalysis.model_validate(audit_resp.json()["quant"])
    assert len(quant.benchmarks.comparisons) == 2
    assert len(quant.scenarios) == 4
    assert "debt" in quant.screener.underweight_classes


