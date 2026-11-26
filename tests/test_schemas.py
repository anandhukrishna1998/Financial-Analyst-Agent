from decimal import Decimal

import pytest
from pydantic import ValidationError

from financial_analyst.config import Settings, get_settings
from financial_analyst.schemas.advisory import (
    AdvisoryBrief,
    AskRequest,
    AskResponse,
    Recommendation,
    ToolTrace,
)
from financial_analyst.schemas.analysis import (
    EurTaxPlan,
    FullQuantAnalysis,
    IndiaFyTaxPlan,
    MonteCarloResult,
    MoverItem,
    RebalancePlan,
    RiskMetrics,
    TaxHarvestReport,
)
from financial_analyst.schemas.portfolio import PortfolioSnapshot
from tests.fixtures.sangam_snapshot import build_demo_snapshot


def test_demo_snapshot_validates_and_preserves_decimal_precision() -> None:
    snap = build_demo_snapshot()
    assert isinstance(snap, PortfolioSnapshot)
    assert snap.display_currency == "EUR"
    assert snap.overview.total_eur == Decimal("45000.00")
    assert any(h.platform_code == "upstox" for h in snap.holdings)
    assert any(h.platform_code == "ibkr" for h in snap.holdings)
    assert any(h.platform_code == "binance" for h in snap.holdings)
    assert any(lot.held_days > 365 for lot in snap.open_lots)
    assert any(320 <= lot.held_days <= 365 for lot in snap.open_lots)
    assert any(lot.unrealized_gain_eur < Decimal("0") for lot in snap.open_lots)
    assert len(snap.net_worth_series) >= 30
    assert all(len(series) >= 30 for series in snap.price_history.values())
    assert snap.lookthrough.overlap_pairs
    assert snap.rebalance.targets_set is True
    assert any(g.kind == "fire" for g in snap.goals)


def test_snapshot_rejects_negative_fx_rate() -> None:
    raw = build_demo_snapshot().model_dump(mode="json")
    raw["fx"]["USD"]["eur"] = "-1.0"
    with pytest.raises(ValidationError):
        PortfolioSnapshot.model_validate(raw)


def test_snapshot_rejects_nan_and_inf_decimals() -> None:
    raw = build_demo_snapshot().model_dump(mode="json")
    raw["overview"]["total_eur"] = "NaN"
    with pytest.raises(ValidationError):
        PortfolioSnapshot.model_validate(raw)

    raw_inf = build_demo_snapshot().model_dump(mode="json")
    raw_inf["holdings"][0]["quantity"] = "Infinity"
    with pytest.raises(ValidationError):
        PortfolioSnapshot.model_validate(raw_inf)


def test_analysis_and_advisory_schemas_reject_non_finite_floats() -> None:
    with pytest.raises(ValidationError):
        RiskMetrics(sharpe_ratio=float("nan"))

    with pytest.raises(ValidationError):
        MonteCarloResult(
            goal_name="FIRE",
            goal_kind="fire",
            target_eur=Decimal("500000"),
            current_eur=Decimal("45000"),
            horizon_months=180,
            paths=2000,
            expected_return_pct=float("inf"),
            annual_volatility_pct=15.0,
            monthly_contribution_eur=Decimal("1000"),
            success_probability_pct=75.0,
            p10_eur=Decimal("300000"),
            p50_eur=Decimal("550000"),
            p90_eur=Decimal("900000"),
            required_monthly_contribution_80pct=Decimal("1150"),
        )


def test_full_quant_analysis_and_advisory_roundtrip() -> None:
    snap = build_demo_snapshot()
    risk = RiskMetrics(
        as_of=snap.as_of,
        observations=35,
        annualized_return_pct=12.4,
        annualized_volatility_pct=14.2,
        sharpe_ratio=0.66,
        sortino_ratio=0.92,
        max_drawdown_pct=-8.5,
        calmar_ratio=1.46,
        var_95_daily_pct=-1.8,
        cvar_95_daily_pct=-2.4,
        hhi=0.25,
        effective_holdings=4.0,
    )
    mover = MoverItem(
        asset="BTC",
        ticker="BTC",
        name="Bitcoin",
        platform="Binance",
        change_pct=5.2,
        change_eur=Decimal("250.00"),
        start_price_eur=Decimal("80000.00"),
        end_price_eur=Decimal("84160.00"),
        days=7,
    )
    rebalance = RebalancePlan(
        targets_set=True,
        total_portfolio_eur=snap.overview.total_eur,
        add_eur=Decimal("1000.00"),
    )
    tax = TaxHarvestReport(
        as_of=snap.as_of,
        india_fy=IndiaFyTaxPlan(
            fy_label="2026-27",
            ltcg_exemption_inr=Decimal("125000"),
            ltcg_remaining_headroom_inr=Decimal("85000"),
        ),
        eur_bucket=EurTaxPlan(),
    )
    mc = MonteCarloResult(
        goal_name="FIRE",
        goal_kind="fire",
        target_eur=Decimal("600000"),
        current_eur=Decimal("45000"),
        horizon_months=180,
        paths=2000,
        expected_return_pct=8.0,
        annual_volatility_pct=14.2,
        monthly_contribution_eur=Decimal("1500"),
        success_probability_pct=82.5,
        p10_eur=Decimal("450000"),
        p50_eur=Decimal("680000"),
        p90_eur=Decimal("1050000"),
        median_reach_months=165,
        required_monthly_contribution_80pct=Decimal("1450"),
    )
    analysis = FullQuantAnalysis(
        as_of=snap.as_of,
        risk=risk,
        movers_7d=[mover],
        rebalance=rebalance,
        tax=tax,
        monte_carlo=[mc],
    )
    assert analysis.risk.hhi == 0.25

    brief = AdvisoryBrief(
        as_of=snap.as_of,
        display_currency="EUR",
        headline="Portfolio health is solid with equity overweight.",
        executive_summary="Total portfolio EUR 45,000.00 across IBKR, Upstox, Binance.",
        recommendations=[
            Recommendation(
                priority="high",
                category="rebalance",
                title="Direct new cash to debt/gold underweight",
                rationale="Reduces drift without triggering taxable sales.",
                estimated_impact_eur=Decimal("1000.00"),
                as_of=snap.as_of,
            )
        ],
    )
    req = AskRequest(question="How is my portfolio doing?", mode="ask", snapshot=snap)
    resp = AskResponse(
        answer="Total net worth is EUR 45,000.00.",
        structured_brief=brief,
        tools_called=["quant_risk"],
        model="fake-model",
        trace=[ToolTrace(tool_id="quant_risk", agent="PortfolioQuantAgent")],
    )
    assert AskResponse.model_validate_json(resp.model_dump_json()) == resp
    assert req.mode == "ask"


def test_settings_redacts_api_keys_in_repr_and_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANALYST_PROVIDER", "groq")
    monkeypatch.setenv("ANALYST_GOOGLE_API_KEY", "AIzaSuperSecretGoogleKey123")
    monkeypatch.setenv("ANALYST_GROQ_API_KEY", "gsk_SuperSecretGroqKey456")
    monkeypatch.setenv("ANALYST_OPENAI_API_KEY", "sk-SuperSecretOpenAIKey789")
    get_settings.cache_clear()
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.provider == "groq"
    assert settings.port == 8001
    assert settings.host == "127.0.0.1"
    assert settings.risk_free_rate_pct == 3.0
    assert settings.cache_ttl_seconds == 300
    assert settings.get_api_key() == "gsk_SuperSecretGroqKey456"
    rendered_repr = repr(settings)
    rendered_str = str(settings)
    secrets = (
        "AIzaSuperSecretGoogleKey123",
        "gsk_SuperSecretGroqKey456",
        "sk-SuperSecretOpenAIKey789",
    )
    for secret in secrets:
        assert secret not in rendered_repr
        assert secret not in rendered_str
    get_settings.cache_clear()
