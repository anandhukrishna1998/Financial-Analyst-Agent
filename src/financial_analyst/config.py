"""Application configuration with secret redaction."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["google", "groq", "openai", "fake"]


class Settings(BaseSettings):
    """Runtime settings loaded from ``ANALYST_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="ANALYST_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: ProviderName = "google"
    fast_model: str = "gemini-2.5-flash"
    reasoning_model: str = "gemini-2.5-pro"
    groq_fast_model: str = "llama-3.3-70b-versatile"
    groq_reasoning_model: str = "llama-3.3-70b-versatile"
    openai_fast_model: str = "gpt-4o-mini"
    openai_reasoning_model: str = "gpt-4o"

    google_api_key: SecretStr | None = Field(default=None, repr=False)
    groq_api_key: SecretStr | None = Field(default=None, repr=False)
    openai_api_key: SecretStr | None = Field(default=None, repr=False)

    risk_free_rate_pct: float = 3.0
    cache_ttl_seconds: int = Field(default=300, ge=0)
    host: str = "127.0.0.1"
    port: int = Field(default=8001, ge=1, le=65535)
    log_level: str = "INFO"
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_revisions: int = Field(default=1, ge=0, le=3)

    @field_validator("risk_free_rate_pct", "request_timeout_seconds")
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Setting must be a finite number")
        return value

    def get_api_key(self, provider: ProviderName | None = None) -> str | None:
        """Return the raw API key for the requested or active provider."""
        target = provider or self.provider
        secret_map: dict[str, SecretStr | None] = {
            "google": self.google_api_key,
            "groq": self.groq_api_key,
            "openai": self.openai_api_key,
        }
        secret = secret_map.get(target)
        if secret is None:
            return None
        raw = secret.get_secret_value().strip()
        return raw or None

    def __str__(self) -> str:
        return repr(self)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


__all__ = ["ProviderName", "Settings", "get_settings"]
