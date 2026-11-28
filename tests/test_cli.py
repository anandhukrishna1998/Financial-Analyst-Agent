"""Tests for the analyst CLI and backwards-compatible financial_agent.py wrapper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import financial_agent
from financial_analyst import cli
from financial_analyst.connectors import MarketDataTool, WebResearchTool, build_demo_snapshot
from financial_analyst.schemas.advisory import AdvisoryBrief, AskResponse
from financial_analyst.schemas.analysis import FullQuantAnalysis


@pytest.fixture(autouse=True)
def _mock_offline_connectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent real network calls to Yahoo Finance and DuckDuckGo during CLI tests."""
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
        raise AssertionError("Real network connector must not be called in CLI tests")

    monkeypatch.setattr("yfinance.Ticker", _no_network)
    monkeypatch.setattr("duckduckgo_search.DDGS", _no_network)


def _write_demo_snapshot(tmp_path: Path) -> Path:
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(build_demo_snapshot().model_dump_json(indent=2), encoding="utf-8")
    return snapshot_path


def test_cli_ask_prints_markdown_and_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """analyst ask supports markdown and --json outputs with snapshot file."""
    snapshot_path = _write_demo_snapshot(tmp_path)
    monkeypatch.setenv("ANALYST_PROVIDER", "fake")

    code = cli.main(["ask", "What is my net worth?", "--snapshot", str(snapshot_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert out.strip()

    code_json = cli.main(
        ["ask", "What is my net worth?", "--snapshot", str(snapshot_path), "--json"]
    )
    assert code_json == 0
    parsed = AskResponse.model_validate_json(capsys.readouterr().out)
    assert parsed.status in {"ok", "partial"}


def test_cli_audit_prints_executive_summary_recommendations_and_quant_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """analyst audit --snapshot <path> prints summary, recommendations, and quant tables."""
    snapshot_path = _write_demo_snapshot(tmp_path)
    monkeypatch.setenv("ANALYST_PROVIDER", "fake")

    code = cli.main(["audit", "--snapshot", str(snapshot_path), "--add-eur", "500"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Executive Summary" in out
    assert "Recommendations" in out
    assert "Risk" in out
    assert "Rebalance" in out
    assert "Tax" in out

    code_json = cli.main(["audit", "--snapshot", str(snapshot_path), "--json"])
    assert code_json == 0
    payload = json.loads(capsys.readouterr().out)
    FullQuantAnalysis.model_validate(payload["quant"])
    AdvisoryBrief.model_validate(payload["brief"])
    AskResponse.model_validate(payload["response"])


def test_cli_serve_invokes_uvicorn_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """analyst serve passes factory app path, host, and port to uvicorn.run."""
    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(app_target: str, **kwargs: Any) -> None:
        captured["target"] = app_target
        captured.update(kwargs)

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", _fake_uvicorn_run)

    code = cli.main(["serve", "--host", "0.0.0.0", "--port", "8099"])
    assert code == 0
    assert captured["target"] == "financial_analyst.api.app:create_app"
    assert captured["factory"] is True
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 8099


def test_cli_rejects_blank_question(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """analyst ask rejects whitespace-only questions cleanly without traceback."""
    monkeypatch.setenv("ANALYST_PROVIDER", "fake")
    code = cli.main(["ask", "   "])
    assert code != 0
    err = capsys.readouterr().err
    assert "question" in err.lower()


def test_financial_agent_wrapper_has_no_phidata_and_runs_demo(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """financial_agent.py wraps financial_analyst cleanly without legacy phidata imports."""
    source = Path(financial_agent.__file__).read_text(encoding="utf-8")
    assert "phi." not in source
    assert "phidata" not in source

    monkeypatch.setenv("ANALYST_PROVIDER", "fake")
    code = financial_agent.main([])
    assert code == 0
    out = capsys.readouterr().out
    assert "Executive Summary" in out


def test_cli_handles_oserror_when_snapshot_is_directory_or_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--snapshot raising OSError (e.g. PermissionError) returns clean exit code 2."""
    snap_file = _write_demo_snapshot(tmp_path)
    monkeypatch.setenv("ANALYST_PROVIDER", "fake")
    monkeypatch.setattr(
        cli,
        "load_snapshot_from_file",
        lambda path: (_ for _ in ()).throw(PermissionError("permission denied")),
    )
    code = cli.main(["ask", "What is my net worth?", "--snapshot", str(snap_file)])
    assert code == 2
    err = capsys.readouterr().err
    assert "Error:" in err


def test_cli_scrubs_configured_secret_from_error_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI ask/audit scrubs configured API keys before printing errors to stderr."""
    secret = "sk-cli-secret-should-redact"
    monkeypatch.setenv("ANALYST_PROVIDER", "openai")
    monkeypatch.setenv("ANALYST_OPENAI_API_KEY", secret)
    monkeypatch.setattr(
        cli,
        "run_analysis",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError(f"upstream failed with {secret}")),
    )

    code = cli.main(["ask", "What is my net worth?"])
    assert code == 1
    err = capsys.readouterr().err
    assert secret not in err
    assert "[REDACTED]" in err

