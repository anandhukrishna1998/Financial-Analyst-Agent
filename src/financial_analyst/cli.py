"""Command-line interface for Financial Analyst (`analyst ask|audit|serve`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import Literal

import uvicorn

from financial_analyst.agents.critic import convert_eur_to_display
from financial_analyst.agents.graph import run_analysis
from financial_analyst.api.routes import (
    _scrub_ask_response,
    execute_portfolio_audit,
)
from financial_analyst.config import (
    ProviderName,
    Settings,
    collect_known_secrets,
    scrub_secrets,
)
from financial_analyst.connectors import build_demo_snapshot, load_snapshot_from_file
from financial_analyst.llm.router import LLMRouter
from financial_analyst.schemas.advisory import AdvisoryBrief, AskResponse
from financial_analyst.schemas.analysis import FullQuantAnalysis
from financial_analyst.schemas.portfolio import PortfolioSnapshot


def _parse_non_negative_decimal(raw: str) -> Decimal:
    try:
        val = Decimal(raw.strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid --add-eur amount: {raw!r}") from exc
    if not val.is_finite() or val < Decimal("0"):
        raise ValueError(f"--add-eur must be a finite non-negative number, got {raw!r}")
    return val


def _load_snapshot(snapshot_path: str | None) -> PortfolioSnapshot:
    if snapshot_path:
        return load_snapshot_from_file(snapshot_path)
    return build_demo_snapshot()


def _format_audit_report(
    snapshot: PortfolioSnapshot,
    quant: FullQuantAnalysis,
    brief: AdvisoryBrief,
    response: AskResponse,
) -> str:
    """Format a readable multi-section audit report for terminal display."""
    lines: list[str] = []
    lines.append(f"=== {brief.headline} ===")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(brief.executive_summary)
    lines.append("")

    lines.append("## Recommendations")
    for idx, rec in enumerate(brief.recommendations, start=1):
        impact = ""
        if rec.estimated_impact_eur is not None:
            impact_disp, ccy = convert_eur_to_display(rec.estimated_impact_eur, snapshot)
            impact = f" [est. impact: {impact_disp:.2f} {ccy}]"
        lines.append(f"{idx}. [{rec.priority.upper()}] {rec.title} ({rec.category}){impact}")
        lines.append(f"   {rec.rationale}")
    lines.append("")

    lines.append("## Quant Summary: Risk & Concentration")
    risk = quant.risk
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Observations | {risk.observations} |")
    lines.append(f"| HHI | {risk.hhi:.4f} |")
    lines.append(f"| Effective Holdings | {risk.effective_holdings:.2f} |")
    lines.append(f"| Top Holding Weight (%) | {risk.top_holding_weight_pct:.2f} |")
    lines.append(f"| Top 3 Weight (%) | {risk.top_3_weight_pct:.2f} |")
    if risk.annualized_volatility_pct is not None:
        lines.append(f"| Annualized Volatility (%) | {risk.annualized_volatility_pct:.2f} |")
    if risk.sharpe_ratio is not None:
        lines.append(f"| Sharpe Ratio | {risk.sharpe_ratio:.2f} |")
    if risk.max_drawdown_pct is not None:
        lines.append(f"| Max Drawdown (%) | {risk.max_drawdown_pct:.2f} |")
    lines.append("")

    lines.append("## Quant Summary: Rebalance Plan")
    rebalance = quant.rebalance
    lines.append(
        f"Targets Set: {rebalance.targets_set} | "
        f"Max Drift: {rebalance.max_drift_pct:.2f}% | "
        f"New Cash: {rebalance.add_eur:.2f} EUR"
    )
    if rebalance.new_cash_allocations:
        lines.append("| Asset Class | New Cash Buy (EUR) |")
        lines.append("| --- | --- |")
        for alloc in rebalance.new_cash_allocations:
            lines.append(f"| {alloc.asset_class} | {alloc.amount_eur:.2f} |")
    if rebalance.full_rebalance_trades:
        lines.append("| Asset Class | Action | Current (%) | Target (%) | Amount (EUR) |")
        lines.append("| --- | --- | --- | --- | --- |")
        for trade in rebalance.full_rebalance_trades:
            lines.append(
                f"| {trade.asset_class} | {trade.action} | {trade.current_pct:.2f} | "
                f"{trade.target_pct:.2f} | {trade.amount_eur:.2f} |"
            )
    lines.append("")

    lines.append("## Quant Summary: Tax Optimization")
    india = quant.tax.india_fy
    eur_tax = quant.tax.eur_bucket
    lines.append(
        f"India FY {india.fy_label}: LTCG remaining headroom "
        f"INR {india.ltcg_remaining_headroom_inr:.2f} "
        f"(exemption INR {india.ltcg_exemption_inr:.2f}); "
        f"estimated harvestable LTCG INR {india.estimated_harvestable_ltcg_inr:.2f}."
    )
    lines.append(
        f"EUR Bucket (IBKR/Binance): harvestable unrealized losses "
        f"{eur_tax.total_harvestable_loss_eur:.2f} EUR "
        f"({len(eur_tax.loss_harvest_candidates)} candidate(s))."
    )
    lines.append("")

    if quant.monte_carlo:
        lines.append("## Quant Summary: Goal Monte Carlo Projections")
        lines.append("| Goal | Horizon (mo) | Success (%) | Median P50 (EUR) |")
        lines.append("| --- | --- | --- | --- |")
        for mc in quant.monte_carlo:
            lines.append(
                f"| {mc.goal_name} | {mc.horizon_months} | "
                f"{mc.success_probability_pct:.1f} | {mc.p50_eur:.2f} |"
            )
        lines.append("")

    if quant.benchmarks.comparisons:
        lines.append("## Quant Summary: Benchmark Comparison")
        lines.append("| Benchmark | Common Horizons | Excess Returns (%) |")
        lines.append("| --- | --- | --- |")
        for comp in quant.benchmarks.comparisons:
            horizons = ", ".join(comp.excess_return_pct.keys()) or "n/a"
            excess_vals = ", ".join(
                f"{k}: {v:+.2f}%" for k, v in comp.excess_return_pct.items()
            ) or "n/a"
            lines.append(f"| {comp.benchmark} | {horizons} | {excess_vals} |")
        lines.append("")

    if quant.scenarios:
        lines.append("## Quant Summary: Stress Test Scenarios")
        lines.append("| Scenario | Stressed Total (EUR) | Delta (%) | Stressed HHI |")
        lines.append("| --- | --- | --- | --- |")
        for sc in quant.scenarios:
            lines.append(
                f"| {sc.scenario_name} | {sc.stressed_total_eur:.2f} | "
                f"{sc.delta_pct:+.2f} | {sc.stressed_hhi:.4f} |"
            )
        lines.append("")

    if quant.screener.candidates:
        lines.append("## Underweight Asset Class ETF Screener")
        lines.append("| Symbol | Class | Market | Currency | TER (%) |")
        lines.append("| --- | --- | --- | --- | --- |")
        for cand in quant.screener.candidates:
            lines.append(
                f"| {cand.symbol} | {cand.asset_class} | {cand.domicile_market} | "
                f"{cand.currency} | {cand.ter_pct:.2f} |"
            )
        lines.append("")

    if brief.risks or brief.assumptions_and_gaps:
        lines.append("## Risks & Disclosures")
        for risk_item in brief.risks:
            lines.append(f"- Risk: {risk_item}")
        for gap in brief.assumptions_and_gaps:
            lines.append(f"- Gap: {gap}")
        lines.append("")

    if response.answer.strip():
        lines.append("## Committee Narrative")
        lines.append(response.answer.strip())
        lines.append("")

    lines.append(brief.disclaimer)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``analyst`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="analyst",
        description="Read-only multi-agent portfolio intelligence and advisory CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Ask a portfolio question.")
    ask_parser.add_argument("question", help="Natural-language portfolio question.")
    ask_parser.add_argument("--snapshot", default=None, help="Path to Sangam JSON snapshot.")
    ask_parser.add_argument(
        "--add-eur",
        default="0",
        help="Optional new monthly/lump-sum cash in EUR for rebalance planning.",
    )
    ask_parser.add_argument(
        "--mode",
        choices=("ask", "brief", "audit"),
        default="ask",
        help="Orchestration mode (default: ask).",
    )
    ask_parser.add_argument(
        "--provider",
        choices=("google", "groq", "openai", "fake"),
        default=None,
        help="Optional LLM provider override.",
    )
    ask_parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured AskResponse JSON instead of markdown.",
    )

    audit_parser = subparsers.add_parser(
        "audit",
        help="Run full deterministic quant + multi-agent committee portfolio audit.",
    )
    audit_parser.add_argument("--snapshot", default=None, help="Path to Sangam JSON snapshot.")
    audit_parser.add_argument(
        "--add-eur",
        default="0",
        help="Optional new cash in EUR for rebalance planning.",
    )
    audit_parser.add_argument(
        "--provider",
        choices=("google", "groq", "openai", "fake"),
        default=None,
        help="Optional LLM provider override.",
    )
    audit_parser.add_argument(
        "--json",
        action="store_true",
        help="Output full JSON (quant + brief + response).",
    )

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI service via uvicorn.")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_parser.add_argument("--port", type=int, default=8001, help="Bind port (default: 8001).")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``analyst`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "serve":
        uvicorn.run(
            "financial_analyst.api.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    try:
        add_eur = _parse_non_negative_decimal(args.add_eur)
        snapshot = _load_snapshot(args.snapshot)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    settings = Settings()
    secrets = collect_known_secrets(settings)
    provider_override: ProviderName | None = args.provider
    router = LLMRouter(settings=settings)

    if args.command == "ask":
        question = str(args.question)
        if not question.strip():
            print("Error: question must not be empty or whitespace-only.", file=sys.stderr)
            return 2
        mode: Literal["ask", "brief", "audit"] = args.mode
        try:
            response = run_analysis(
                snapshot=snapshot,
                question=question,
                mode=mode,
                provider_override=provider_override,
                add_eur=add_eur,
                llm_router=router,
                settings=settings,
            )
            response = _scrub_ask_response(response, secrets)
        except Exception as exc:
            print(f"Error: {scrub_secrets(str(exc), *secrets)}", file=sys.stderr)
            return 1

        if args.json:
            print(scrub_secrets(response.model_dump_json(indent=2), *secrets))
        else:
            print(scrub_secrets(response.answer, *secrets))
        return 0

    if args.command == "audit":
        try:
            payload = execute_portfolio_audit(
                snapshot=snapshot,
                settings=settings,
                llm_router=router,
                add_eur=add_eur,
                provider_override=provider_override,
            )
        except Exception as exc:
            print(f"Error: {scrub_secrets(str(exc), *secrets)}", file=sys.stderr)
            return 1

        if args.json:
            print(scrub_secrets(payload.model_dump_json(indent=2), *secrets))
        else:
            report = _format_audit_report(
                snapshot,
                payload.quant,
                payload.brief,
                payload.response,
            )
            print(scrub_secrets(report, *secrets))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
