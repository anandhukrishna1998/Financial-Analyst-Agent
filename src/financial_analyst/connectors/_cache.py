"""Thread-safe in-memory TTL cache shared by market data and web research connectors."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class TTLCache[T]:
    """Simple thread-safe in-memory key-value cache with per-entry expiration."""

    def __init__(
        self,
        ttl_seconds: int = 300,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative")
        self._ttl_seconds = ttl_seconds
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, T]] = {}

    def get(self, key: str) -> T | None:
        """Return a cached value if present and unexpired, else None."""
        if self._ttl_seconds == 0:
            return None
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value: T) -> None:
        """Store ``value`` under ``key`` for ``ttl_seconds``."""
        if self._ttl_seconds == 0:
            return
        expires_at = self._clock() + float(self._ttl_seconds)
        with self._lock:
            self._store[key] = (expires_at, value)

    def clear(self) -> None:
        """Remove all cached entries."""
        with self._lock:
            self._store.clear()


__all__ = ["TTLCache"]
