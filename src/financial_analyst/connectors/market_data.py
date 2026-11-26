"""Yahoo Finance symbol resolution and thread-safe TTL-cached market data connector."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import yfinance as yf

from financial_analyst.connectors._cache import TTLCache
from financial_analyst.schemas.portfolio import PricePoint

logger = logging.getLogger(__name__)

_ISIN_MF_RE = re.compile(r"^INF[A-Z0-9]{9}$")
_YAHOO_EXCHANGE_SUFFIX_RE = re.compile(r"\.(NS|BO|DE|AS|L|PA|MI|SW|TO|HK|AX|SI)$")
_NON_YAHOO_KINDS = frozenset({"mf", "mutual_fund", "mutualfund", "cash", "fd", "bond", "sgb"})
_EQUITY_KINDS = frozenset({"stock", "equity", "etf"})
_CRYPTO_QUOTES = frozenset({"EUR", "USD", "GBP", "INR"})

_UCITS_SYMBOL_MAP: dict[str, str] = {
    "VWCE": "VWCE.DE",
    "IWDA": "IWDA.AS",
    "IS3N": "IS3N.DE",
    "EUNL": "EUNL.DE",
    "SXR8": "SXR8.DE",
    "CSPX": "CSPX.L",
    "VUAA": "VUAA.DE",
    "VUSA": "VUSA.L",
    "VWRL": "VWRL.AS",
    "EMIM": "EMIM.AS",
    "AGGH": "AGGH.DE",
    "IGLN": "IGLN.L",
    "SGLD": "SGLD.L",
}


def resolve_yahoo_symbol(
    ticker: str,
    platform_code: str,
    currency: str | None,
    kind: str,
) -> str | None:
    """Resolve a Sangam holding ticker into a Yahoo Finance symbol or ``None`` if unsupported."""
    raw = ticker.strip().upper()
    if not raw:
        return None

    platform = platform_code.strip().lower()
    curr = (currency or "").strip().upper() or None
    kind_norm = kind.strip().lower()

    if kind_norm in _NON_YAHOO_KINDS or _ISIN_MF_RE.match(raw):
        return None
    if raw == "SGB" or (platform == "upstox" and kind_norm == "gold"):
        return None

    if (
        raw.startswith("^")
        or "=" in raw
        or "-" in raw
        or _YAHOO_EXCHANGE_SUFFIX_RE.search(raw) is not None
    ):
        return raw

    if platform == "binance" or kind_norm == "crypto":
        quote = curr if curr in _CRYPTO_QUOTES else "EUR"
        return f"{raw}-{quote}"

    if platform == "upstox" or curr == "INR":
        if kind_norm in _EQUITY_KINDS:
            return f"{raw}.NS"
        return None

    if raw in _UCITS_SYMBOL_MAP:
        return _UCITS_SYMBOL_MAP[raw]

    if curr == "USD" and kind_norm in _EQUITY_KINDS:
        return raw.replace(".", "-")

    return None


def _finite_float(value: Any) -> float | None:
    """Convert numeric value to a finite Python float or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _read_fast_info(ticker_obj: Any, key: str) -> Any:
    """Safely inspect ``ticker_obj.fast_info`` regardless of dict or object representation."""
    try:
        fast_info = getattr(ticker_obj, "fast_info", None)
    except Exception:
        return None
    if fast_info is None:
        return None
    if isinstance(fast_info, dict):
        return fast_info.get(key)
    try:
        return fast_info[key]
    except Exception:
        return getattr(fast_info, key, None)


class MarketDataTool:
    """Read-only Yahoo Finance quote, fundamentals, and price history fetcher with TTL cache."""

    def __init__(
        self,
        cache_ttl_seconds: int = 300,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._quote_cache: TTLCache[dict[str, Any]] = TTLCache(
            ttl_seconds=cache_ttl_seconds,
            clock=clock,
        )
        self._history_cache: TTLCache[list[PricePoint]] = TTLCache(
            ttl_seconds=cache_ttl_seconds,
            clock=clock,
        )

    def clear_cache(self) -> None:
        """Clear all cached quotes and historical series."""
        self._quote_cache.clear()
        self._history_cache.clear()

    def fetch_quote_and_fundamentals(self, symbol: str) -> dict[str, Any]:
        """Fetch latest quote and valuation fundamentals for ``symbol`` with graceful fallback."""
        clean_symbol = symbol.strip().upper()
        if not clean_symbol:
            return {"symbol": symbol, "source": "yfinance", "error": "empty_symbol"}

        cached = self._quote_cache.get(clean_symbol)
        if cached is not None:
            hit = dict(cached)
            hit["cached"] = True
            return hit

        try:
            ticker_obj = yf.Ticker(clean_symbol)
            raw_info = getattr(ticker_obj, "info", None)
            info: dict[str, Any] = raw_info if isinstance(raw_info, dict) else {}

            price = (
                _finite_float(info.get("regularMarketPrice"))
                or _finite_float(info.get("currentPrice"))
                or _finite_float(info.get("previousClose"))
                or _finite_float(_read_fast_info(ticker_obj, "lastPrice"))
            )
            if not info and price is None:
                return {"symbol": clean_symbol, "source": "yfinance", "error": "no_data"}

            payload: dict[str, Any] = {
                "symbol": clean_symbol,
                "short_name": info.get("shortName") or info.get("longName"),
                "currency": info.get("currency") or _read_fast_info(ticker_obj, "currency"),
                "exchange": info.get("exchange"),
                "quote_type": info.get("quoteType"),
                "price": price,
                "previous_close": _finite_float(info.get("previousClose")),
                "day_change_pct": _finite_float(info.get("regularMarketChangePercent")),
                "market_cap": _finite_float(info.get("marketCap")),
                "trailing_pe": _finite_float(info.get("trailingPE")),
                "forward_pe": _finite_float(info.get("forwardPE")),
                "price_to_book": _finite_float(info.get("priceToBook")),
                "dividend_yield": _finite_float(info.get("dividendYield")),
                "beta": _finite_float(info.get("beta")),
                "fifty_two_week_high": _finite_float(info.get("fiftyTwoWeekHigh")),
                "fifty_two_week_low": _finite_float(info.get("fiftyTwoWeekLow")),
                "sector": info.get("sector"),
                "source": "yfinance",
                "cached": False,
            }
            self._quote_cache.set(clean_symbol, dict(payload))
            return payload
        except Exception as exc:
            logger.warning(
                "yfinance quote lookup failed for %s: %s",
                clean_symbol,
                type(exc).__name__,
            )
            return {
                "symbol": clean_symbol,
                "source": "yfinance",
                "error": str(exc) or type(exc).__name__,
            }

    def fetch_history(self, symbol: str, period: str = "1y") -> list[PricePoint]:
        """Fetch daily closing prices as ``PricePoint`` entries, returning ``[]`` on failure."""
        clean_symbol = symbol.strip().upper()
        clean_period = period.strip() or "1y"
        if not clean_symbol:
            return []

        cache_key = f"{clean_symbol}:{clean_period}"
        cached = self._history_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        try:
            ticker_obj = yf.Ticker(clean_symbol)
            df = ticker_obj.history(period=clean_period, auto_adjust=True)
            if df is None or getattr(df, "empty", True):
                return []

            close_col = "Close" if "Close" in df.columns else "Adj Close"
            if close_col not in df.columns:
                return []

            points: list[PricePoint] = []
            for idx, raw_val in df[close_col].items():
                val = _finite_float(raw_val)
                if val is None or val < 0.0:
                    continue
                date_str = idx.date().isoformat() if hasattr(idx, "date") else str(idx)[:10]
                points.append(
                    PricePoint(
                        date=date_str,
                        value_eur=Decimal(f"{val:.6f}"),
                    )
                )

            if points:
                self._history_cache.set(cache_key, list(points))
            return points
        except Exception as exc:
            logger.warning(
                "yfinance history lookup failed for %s (%s): %s",
                clean_symbol,
                clean_period,
                type(exc).__name__,
            )
            return []


__all__ = ["MarketDataTool", "resolve_yahoo_symbol"]
