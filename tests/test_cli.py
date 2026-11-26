"""Tests for the analyst CLI and backwards-compatible financial_agent.py wrapper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import financial_agent
from financial_analyst import cli
from financial_analyst.connectors import build_demo_snapshot
from financial_analyst.schemas.advisory import AdvisoryBrief, AskResponse
from financial_analyst.schemas.analysis import FullQuantAnalysis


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
