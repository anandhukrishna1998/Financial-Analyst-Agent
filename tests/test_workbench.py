"""Tests for the upgraded Streamlit Portfolio Intelligence Workbench (`playground.py`)."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from financial_analyst.connectors import build_demo_snapshot
from financial_analyst.llm.router import FakeLLM
from financial_analyst.schemas.advisory import AdvisoryBrief, AskResponse
from financial_analyst.schemas.analysis import (
    MonteCarloResult,
    MoverItem,
    RebalancePlan,
    RiskMetrics,
    TaxHarvestReport,
)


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


def test_execute_workbench_chat_local_and_remote_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
