"""Multi-agent advisory brief and FastAPI request/response schemas."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from financial_analyst.schemas.portfolio import (
    FiniteDecimal,
    FiniteFloat,
    NonNegativeDecimal,
    PortfolioSnapshot,
)


class Recommendation(BaseModel):
    """Single actionable analytical recommendation."""

    model_config = ConfigDict(extra="ignore")

    priority: Literal["high", "medium", "low"]
    category: str
    title: str
    rationale: str
    estimated_impact_eur: FiniteDecimal | None = None
    as_of: str | None = None


class AdvisoryBrief(BaseModel):
    """Structured investment committee advisory brief."""

    model_config = ConfigDict(extra="ignore")

    as_of: str | None = None
    display_currency: str = "EUR"
    headline: str
    executive_summary: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    assumptions_and_gaps: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Analytical decision-support only; not licensed financial, investment, or tax advice."
    )


class ToolTrace(BaseModel):
    """Execution trace entry for an agent/tool invocation."""

    model_config = ConfigDict(extra="ignore")

    tool_id: str
    agent: str
    status: Literal["ok", "error", "skipped"] = "ok"
    duration_ms: FiniteFloat | None = None
    summary: str | None = None


class AskRequest(BaseModel):
    """Input payload for /v1/ask and /v1/ask/stream."""

    model_config = ConfigDict(extra="ignore")

    question: str = Field(..., min_length=1)
    mode: Literal["ask", "brief", "audit"] = "ask"
    history: list[tuple[str, str]] = Field(default_factory=list)
    snapshot: PortfolioSnapshot
    add_eur: NonNegativeDecimal = Decimal("0.00")


class AskResponse(BaseModel):
    """Output payload returned to Sangam, CLI, or Streamlit."""

    model_config = ConfigDict(extra="ignore")

    answer: str
    structured_brief: AdvisoryBrief | None = None
    tools_called: list[str] = Field(default_factory=list)
    model: str = ""
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    status: Literal["ok", "partial", "error"] = "ok"
    trace: list[ToolTrace] = Field(default_factory=list)


__all__ = [
    "AdvisoryBrief",
    "AskRequest",
    "AskResponse",
    "Recommendation",
    "ToolTrace",
]
