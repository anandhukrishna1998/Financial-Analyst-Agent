"""DuckDuckGo web/news research connector with strict untrusted-snippet sanitization."""

from __future__ import annotations

import logging
import re
import unicodedata
import warnings
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import duckduckgo_search

from financial_analyst.connectors._cache import TTLCache

logger = logging.getLogger(__name__)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FRAME_MARKER_RE = re.compile(r"\[/?\s*UNTRUSTED_EXTERNAL_TEXT\s*\]", re.IGNORECASE)
_INJECTION_PATTERNS = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules|directives)"
    r"|disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+"
    r"(?:instructions|prompts|rules|directives)"
    r"|</?(?:system|assistant|user|instructions?|prompt)>"
    r"|<\|[^|>]{1,40}\|>"
    r"|\[/?INST\]"
    r"|(?:^|\s)(?:#{1,6}\s*)?(?:SYSTEM|ASSISTANT|DEVELOPER)\s*:"
    r"|you\s+must\s+now"
    r"|reveal\s+(?:the\s+|your\s+)?(?:api[_ ]?keys?|secrets?|system\s+prompt)"
    r")",
    re.IGNORECASE,
)


def _strip_control_chars(text: str) -> str:
    """Strip ANSI escapes, ASCII/Unicode control characters, and bidi/zero-width overrides."""
    without_ansi = _ANSI_ESCAPE_RE.sub(" ", text)
    normalized = without_ansi.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned_chars = [
        ch
        for ch in normalized
        if unicodedata.category(ch) not in {"Cc", "Cf"}
    ]
    return " ".join("".join(cleaned_chars).split())


def sanitize_untrusted_text(
    text: str,
    *,
    max_chars: int = 500,
    wrap: bool = True,
) -> str:
    """Sanitize external text against control-char, marker breakout, and injection payloads."""
    stripped = _strip_control_chars(text)
    without_markers = _FRAME_MARKER_RE.sub(" [redacted-marker] ", stripped)
    neutralized = _INJECTION_PATTERNS.sub(" [redacted-instruction] ", without_markers)
    collapsed = " ".join(neutralized.split())
    if len(collapsed) > max_chars:
        collapsed = collapsed[: max(1, max_chars - 3)].rstrip() + "..."
    if wrap:
        return f"[UNTRUSTED_EXTERNAL_TEXT] {collapsed} [/UNTRUSTED_EXTERNAL_TEXT]"
    return collapsed


def _sanitize_url(raw_url: Any) -> str:
    """Allow only clean http:// or https:// URLs without embedded credentials."""
    if not isinstance(raw_url, str):
        return ""
    cleaned = _strip_control_chars(raw_url).strip()
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return ""
    if parts.username is not None or parts.password is not None:
        return ""
    return cleaned


class WebResearchTool:
    """Read-only DuckDuckGo news and web search tool with TTL caching and injection framing."""

    def __init__(
        self,
        cache_ttl_seconds: int = 300,
        max_snippet_chars: int = 500,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_snippet_chars = max_snippet_chars
        self._cache: TTLCache[list[dict[str, Any]]] = TTLCache(
            ttl_seconds=cache_ttl_seconds,
            clock=clock,
        )

    def clear_cache(self) -> None:
        """Clear all cached search responses."""
        self._cache.clear()

    def _normalize_results(self, raw_items: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_items, list):
            return []
        sanitized: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            title = sanitize_untrusted_text(
                str(item.get("title") or ""),
                max_chars=200,
                wrap=False,
            )
            url = _sanitize_url(item.get("url") or item.get("href") or "")
            raw_body = str(item.get("body") or item.get("snippet") or "")
            snippet = sanitize_untrusted_text(
                raw_body,
                max_chars=self._max_snippet_chars,
                wrap=True,
            )
            source = sanitize_untrusted_text(
                str(item.get("source") or ""),
                max_chars=80,
                wrap=False,
            )
            published = sanitize_untrusted_text(
                str(item.get("date") or ""),
                max_chars=40,
                wrap=False,
            )
            sanitized.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "source": source,
                    "date": published,
                    "untrusted": True,
                }
            )
        return sanitized

    def _run_ddgs(
        self,
        method_name: str,
        query: str,
        max_results: int,
    ) -> list[dict[str, Any]]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            client = duckduckgo_search.DDGS()
        if hasattr(client, "__enter__") and hasattr(client, "__exit__"):
            with client as ddgs:
                method = getattr(ddgs, method_name)
                return list(method(query, max_results=max_results) or [])
        method = getattr(client, method_name)
        return list(method(query, max_results=max_results) or [])

    def _search(
        self,
        primary_method: str,
        query: str,
        max_results: int,
        *,
        fallback_to_text: bool = False,
    ) -> list[dict[str, Any]]:
        clean_query = _strip_control_chars(query)
        if not clean_query or max_results <= 0:
            return []

        cache_key = f"{primary_method}:{clean_query}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return [dict(entry) for entry in cached]

        try:
            raw = self._run_ddgs(primary_method, clean_query, max_results)
            if fallback_to_text and not raw:
                raw = self._run_ddgs("text", clean_query, max_results)
            results = self._normalize_results(raw)[:max_results]
            if results:
                self._cache.set(cache_key, [dict(entry) for entry in results])
            return results
        except Exception as exc:
            logger.warning("DuckDuckGo %s search failed: %s", primary_method, type(exc).__name__)
            return []

    def search_news(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Search recent news via DuckDuckGo, falling back to text search when empty."""
        return self._search("news", query, max_results, fallback_to_text=True)

    def search_web(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Search general web snippets via DuckDuckGo with untrusted-data framing."""
        return self._search("text", query, max_results, fallback_to_text=False)


__all__ = ["WebResearchTool", "sanitize_untrusted_text"]
