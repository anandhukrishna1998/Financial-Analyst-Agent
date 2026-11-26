"""FastAPI application factory with secret-redacting exception handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from financial_analyst import __version__
from financial_analyst.api.routes import (
    AppServices,
    build_router,
    collect_known_secrets,
    scrub_secrets,
)
from financial_analyst.config import Settings
from financial_analyst.connectors import MarketDataTool, WebResearchTool
from financial_analyst.llm.router import LLMRouter

logger = logging.getLogger(__name__)


def _sanitize_validation_errors(
    errors: Any,
    secrets: list[str],
) -> list[dict[str, Any]]:
    """Convert Pydantic/FastAPI validation errors to JSON-safe dicts without secrets."""
    sanitized: list[dict[str, Any]] = []
    if not isinstance(errors, (list, tuple)):
        return [{"msg": "Invalid request payload."}]

    for err in errors:
        if not isinstance(err, dict):
            continue
        loc = list(err.get("loc") or [])
        # Never echo header values in validation responses.
        is_header_loc = any(str(part).lower() in {"header", "x-llm-api-key"} for part in loc)
        entry: dict[str, Any] = {
            "type": str(err.get("type") or "validation_error"),
            "loc": loc,
            "msg": scrub_secrets(str(err.get("msg") or "Validation error"), *secrets),
        }
        if not is_header_loc and "input" in err:
            raw_input = err["input"]
            if isinstance(raw_input, (str, int, float, bool)) or raw_input is None:
                entry["input"] = (
                    scrub_secrets(raw_input, *secrets) if isinstance(raw_input, str) else raw_input
                )
        sanitized.append(entry)
    return sanitized


def _request_secrets(request: Request) -> list[str]:
    services: AppServices | None = getattr(request.app.state, "services", None)
    settings = services.settings if services is not None else None
    header_key = request.headers.get("x-llm-api-key")
    return collect_known_secrets(settings, header_key)


def create_app(
    settings: Settings | None = None,
    llm_router: LLMRouter | None = None,
    market_tool: MarketDataTool | None = None,
    web_tool: WebResearchTool | None = None,
) -> FastAPI:
    """Create and configure the read-only Financial Analyst FastAPI application."""
    active_settings = settings or (
        llm_router.settings if llm_router is not None else Settings()
    )
    active_router = llm_router or LLMRouter(settings=active_settings)
    active_market = market_tool or MarketDataTool(
        cache_ttl_seconds=active_settings.cache_ttl_seconds
    )
    active_web = web_tool or WebResearchTool(
        cache_ttl_seconds=active_settings.cache_ttl_seconds
    )

    app = FastAPI(
        title="Financial Analyst Multi-Agent Service",
        version=__version__,
        description="Read-only LangGraph portfolio intelligence and quantitative advisory API.",
    )
    app.state.services = AppServices(
        settings=active_settings,
        llm_router=active_router,
        market_tool=active_market,
        web_tool=active_web,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        secrets = _request_secrets(request)
        cleaned = _sanitize_validation_errors(exc.errors(), secrets)
        return JSONResponse(status_code=422, content={"detail": cleaned})

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        secrets = _request_secrets(request)
        detail = exc.detail
        if isinstance(detail, str):
            detail = scrub_secrets(detail, *secrets)
        return JSONResponse(status_code=exc.status_code, content={"detail": detail})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        secrets = _request_secrets(request)
        safe_msg = scrub_secrets(str(exc), *secrets)
        logger.error("Unhandled API exception (%s): %s", type(exc).__name__, safe_msg)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    app.include_router(build_router())
    return app


__all__ = ["create_app"]