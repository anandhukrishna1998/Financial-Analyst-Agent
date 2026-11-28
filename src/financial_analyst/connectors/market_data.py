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
from financial_analyst.schemas.portfolio import FxRate, PricePoint, lookup_fx_rate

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
        or _YAHOO_EXCHANGE_SUFFIX_RE.search(raw) is not None
    ):
        return raw

    if platform == "binance" or kind_norm == "crypto":
        if "-" in raw:
            return raw
        quote = curr if curr in _CRYPTO_QUOTES else "EUR"
        return f"{raw}-{quote}"

    if platform == "upstox" or curr == "INR":
        if kind_norm in _EQUITY_KINDS:
            return f"{raw}.NS"
        return None

    if "-" in raw:
        return raw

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


def _first_finite_float(*values: Any) -> float | None:
    """Return the first argument that converts to a finite float (preserving 0.0)."""
    for raw in values:
        num = _finite_float(raw)
        if num is not None:
            return num
    return None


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
        self._fx_cache: TTLCache[Decimal] = TTLCache(
            ttl_seconds=cache_ttl_seconds,
            clock=clock,
        )

    def clear_cache(self) -> None:
        """Clear all cached quotes, historical series, and FX rates."""
        self._quote_cache.clear()
        self._history_cache.clear()
        self._fx_cache.clear()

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

            price = _first_finite_float(
                info.get("regularMarketPrice"),
                info.get("currentPrice"),
                info.get("previousClose"),
                _read_fast_info(ticker_obj, "lastPrice"),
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
                "error": (str(exc)[:200] or type(exc).__name__),
            }

    def _resolve_fx_to_eur(self, currency: str) -> Decimal | None:
        """Resolve a 1-unit ``currency`` -> EUR multiplier via Yahoo Finance FX pairs."""
        ccy = currency.strip().upper()
        if ccy == "EUR":
            return Decimal("1")

        cached = self._fx_cache.get(ccy)
        if cached is not None:
            return cached

        fx_symbol = f"{ccy}EUR=X"
        try:
            fx_ticker = yf.Ticker(fx_symbol)
            rate_val = _finite_float(_read_fast_info(fx_ticker, "lastPrice"))
            if rate_val is None:
                raw_info = getattr(fx_ticker, "info", None)
                if isinstance(raw_info, dict):
                    rate_val = _first_finite_float(
                        raw_info.get("regularMarketPrice"),
                        raw_info.get("previousClose"),
                    )
            if rate_val is None:
                fx_df = fx_ticker.history(period="5d", auto_adjust=True)
                if fx_df is not None and not getattr(fx_df, "empty", True):
                    col = "Close" if "Close" in fx_df.columns else "Adj Close"
                    if col in fx_df.columns:
                        for raw_item in reversed(list(fx_df[col])):
                            candidate = _finite_float(raw_item)
                            if candidate is not None and candidate > 0.0:
                                rate_val = candidate
                                break
            if rate_val is None or rate_val <= 0.0:
                return None
            rate_dec = Decimal(f"{rate_val:.8f}")
            if not rate_dec.is_finite() or rate_dec <= Decimal("0"):
                return None
            self._fx_cache.set(ccy, rate_dec)
            return rate_dec
        except Exception as exc:
            logger.warning("yfinance FX lookup failed for %s: %s", fx_symbol, type(exc).__name__)
            return None

    def _resolve_history_fx_multiplier(
        self,
        ticker_obj: Any,
        *,
        currency: str | None,
        fx_to_eur: Decimal | None,
        fx_rates: dict[str, FxRate] | None,
        auto_fx: bool,
    ) -> Decimal | None:
        """Determine the multiplier converting native historical closes into EUR."""
        if fx_to_eur is not None:
            if not fx_to_eur.is_finite() or fx_to_eur <= Decimal("0"):
                return None
            return fx_to_eur

        raw_ccy: Any = currency
        if raw_ccy is None:
            raw_ccy = _read_fast_info(ticker_obj, "currency")
        if raw_ccy is None:
            raw_info = getattr(ticker_obj, "info", None)
            if isinstance(raw_info, dict):
                raw_ccy = raw_info.get("currency")

        ccy = raw_ccy.strip().upper() if isinstance(raw_ccy, str) and raw_ccy.strip() else None
        if ccy is None:
            return None
        if ccy == "EUR":
            return Decimal("1")

        if fx_rates is not None:
            matched = lookup_fx_rate(fx_rates, ccy)
            if matched is not None:
                return matched.eur

        if auto_fx:
            return self._resolve_fx_to_eur(ccy)

        return None

    def fetch_history(
        self,
        symbol: str,
        period: str = "1y",
        *,
        currency: str | None = None,
        fx_to_eur: Decimal | None = None,
        fx_rates: dict[str, FxRate] | None = None,
        auto_fx: bool = True,
    ) -> list[PricePoint]:
        """Fetch daily closing prices converted to canonical EUR, returning ``[]`` on failure."""
        clean_symbol = symbol.strip().upper()
        clean_period = period.strip() or "1y"
        if not clean_symbol:
            return []

        if fx_to_eur is not None:
            fx_tag = f"fixed:{fx_to_eur}"
        elif fx_rates is not None:
            rates_sig = ",".join(
                f"{k.strip().upper()}={v.eur}" for k, v in sorted(fx_rates.items())
            )
            fx_tag = f"rates:{(currency or '').strip().upper()}:{rates_sig}:auto={int(auto_fx)}"
        else:
            fx_tag = f"ccy={(currency or '').strip().upper()}:auto={int(auto_fx)}"

        cache_key = f"{clean_symbol}:{clean_period}:{fx_tag}"
        cached = self._history_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        try:
            ticker_obj = yf.Ticker(clean_symbol)
            fx_multiplier = self._resolve_history_fx_multiplier(
                ticker_obj,
                currency=currency,
                fx_to_eur=fx_to_eur,
                fx_rates=fx_rates,
                auto_fx=auto_fx,
            )
            if fx_multiplier is None:
                return []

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
                eur_val = (Decimal(f"{val:.6f}") * fx_multiplier).quantize(Decimal("0.000001"))
                points.append(
                    PricePoint(
                        date=date_str,
                        value_eur=eur_val,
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
