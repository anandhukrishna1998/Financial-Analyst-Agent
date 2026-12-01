"""LangGraph state definition with parallel-safe reducers."""

from __future__ import annotations

import operator
from decimal import Decimal
from typing import Annotated, Any, Literal, TypedDict

from financial_analyst.config import ProviderName
from financial_analyst.schemas.advisory import AdvisoryBrief, AskResponse, ToolTrace
from financial_analyst.schemas.portfolio import PortfolioSnapshot

IntentKind = Literal[
    "quick_qa",
    "portfolio_health",
    "rebalance_tax",
    "goal_fire",
    "asset_deep_dive",
    "weekly_brief",
    "full_committee",
]


class AnalystState(TypedDict, total=False):
    """Shared LangGraph state for supervisor, parallel specialists, and critic synthesizer."""

    snapshot: PortfolioSnapshot
    question: str
    mode: Literal["ask", "brief", "audit"]
    history: list[tuple[str, str]]
    add_eur: Decimal
    api_key_override: str | None
    provider_override: ProviderName | None

    intent: IntentKind
    selected_specialists: list[str]
    target_assets: list[str]

    quant_findings: dict[str, Any]
    tax_rebalance_findings: dict[str, Any]
    market_findings: dict[str, Any]
    bull_bear_findings: dict[str, Any]

    tools_called: Annotated[list[str], operator.add]
    trace: Annotated[list[ToolTrace], operator.add]
    specialist_notes: Annotated[list[str], operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    models_used: Annotated[list[str], operator.add]

    revisions: int
    max_revisions: int
    revision_feedback: str | None
    draft_answer: str
    draft_brief: AdvisoryBrief | None
    critic_issues: list[str]
    needs_revision: bool
    final_response: AskResponse | None


__all__ = ["AnalystState", "IntentKind"]
