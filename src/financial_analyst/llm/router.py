"""Multi-provider LLM router with deterministic FakeLLM test double and secret isolation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal

import google.genai as google_genai
import groq
import openai
from google.genai import types as genai_types
from pydantic import BaseModel, ConfigDict, Field

from financial_analyst.config import ProviderName, Settings, get_settings

logger = logging.getLogger(__name__)

TierName = Literal["fast", "reasoning"]


class LLMResponse(BaseModel):
    """Normalized LLM completion response across providers."""

    model_config = ConfigDict(extra="ignore")

    text: str
    model: str
    provider: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


def _estimate_tokens(text: str) -> int:
    """Estimate token count deterministically for FakeLLM responses."""
    return max(1, len(text) // 4) if text else 0


def _redact_secret(message: str, *secrets: str | None) -> str:
    """Remove any secret values from exception or diagnostic strings."""
    cleaned = message
    for secret in secrets:
        if secret:
            trimmed = secret.strip()
            if trimmed:
                cleaned = cleaned.replace(trimmed, "[REDACTED]")
    return cleaned


class FakeLLM:
    """Deterministic scripted or callback-driven LLM test double."""

    def __init__(
        self,
        responses: (
            Sequence[str | dict[str, Any] | LLMResponse]
            | Callable[[dict[str, Any]], str | dict[str, Any] | LLMResponse]
            | None
        ) = None,
    ) -> None:
        self._callback: Callable[[dict[str, Any]], str | dict[str, Any] | LLMResponse] | None = None
        self._scripted: list[str | dict[str, Any] | LLMResponse] = []
        if callable(responses):
            self._callback = responses
        elif responses is not None:
            self._scripted = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._cursor = 0

    def complete(
        self,
        tier: TierName,
        system: str,
        messages: list[dict[str, str]],
        model: str = "fake",
        provider: str = "fake",
    ) -> LLMResponse:
        """Record call metadata (never secrets) and return the next deterministic reply."""
        call_record: dict[str, Any] = {
            "tier": tier,
            "system": system,
            "messages": [dict(m) for m in messages],
            "model": model,
            "provider": provider,
        }
        self.calls.append(call_record)

        if self._callback is not None:
            raw_reply = self._callback(call_record)
        elif self._scripted:
            idx = min(self._cursor, len(self._scripted) - 1)
            raw_reply = self._scripted[idx]
            self._cursor += 1
        else:
            raw_reply = "Analytical summary unavailable: no scripted FakeLLM response provided."

        prompt_chars = system + "".join(m.get("content", "") for m in messages)
        default_in = _estimate_tokens(prompt_chars)

        if isinstance(raw_reply, LLMResponse):
            return raw_reply
        if isinstance(raw_reply, dict):
            text = str(raw_reply.get("text", ""))
            return LLMResponse(
                text=text,
                model=str(raw_reply.get("model", model)),
                provider=str(raw_reply.get("provider", provider)),
                input_tokens=int(raw_reply.get("input_tokens", default_in)),
                output_tokens=int(raw_reply.get("output_tokens", _estimate_tokens(text))),
            )

        text = str(raw_reply)
        return LLMResponse(
            text=text,
            model=model,
            provider=provider,
            input_tokens=default_in,
            output_tokens=_estimate_tokens(text),
        )

    def __call__(
        self,
        tier: TierName,
        system: str,
        messages: list[dict[str, str]],
        model: str = "fake",
        provider: str = "fake",
    ) -> LLMResponse:
        return self.complete(
            tier=tier,
            system=system,
            messages=messages,
            model=model,
            provider=provider,
        )


class LLMRouter:
    """Multi-provider LLM router supporting Google Gemini, Groq, OpenAI, and FakeLLM."""

    def __init__(
        self,
        settings: Settings | None = None,
        fake_llm: (
            FakeLLM
            | Sequence[str | dict[str, Any] | LLMResponse]
            | Callable[[dict[str, Any]], str | dict[str, Any] | LLMResponse]
            | None
        ) = None,
    ) -> None:
        self.settings = settings or get_settings()
        if isinstance(fake_llm, FakeLLM):
            self._fake_llm: FakeLLM | None = fake_llm
        elif fake_llm is not None:
            self._fake_llm = FakeLLM(fake_llm)
        elif self.settings.provider == "fake":
            self._fake_llm = FakeLLM()
        else:
            self._fake_llm = None

    def __repr__(self) -> str:
        return f"LLMRouter(provider={self.settings.provider!r})"

    def __str__(self) -> str:
        return repr(self)

    def resolve_provider(
        self,
        provider_override: ProviderName | None = None,
        api_key_override: str | None = None,
    ) -> ProviderName:
        """Resolve the target provider, defaulting key overrides without provider to Google."""
        if provider_override is not None:
            return provider_override
        if api_key_override is not None and api_key_override.strip():
            return "google"
        if self._fake_llm is not None:
            return "fake"
        return self.settings.provider

    def resolve_model(self, tier: TierName, provider: ProviderName) -> str:
        """Return configured model name for ``(provider, tier)``."""
        if provider == "google":
            return self.settings.fast_model if tier == "fast" else self.settings.reasoning_model
        if provider == "groq":
            return (
                self.settings.groq_fast_model
                if tier == "fast"
                else self.settings.groq_reasoning_model
            )
        if provider == "openai":
            return (
                self.settings.openai_fast_model
                if tier == "fast"
                else self.settings.openai_reasoning_model
            )
        return f"fake-{tier}"

    def is_configured(
        self,
        provider: ProviderName | None = None,
        api_key_override: str | None = None,
    ) -> bool:
        """Return whether the target provider has credentials or FakeLLM active."""
        target = self.resolve_provider(
            provider_override=provider,
            api_key_override=api_key_override,
        )
        if target == "fake":
            return True
        if api_key_override is not None and api_key_override.strip():
            return True
        return bool(self.settings.get_api_key(target))

    def _resolve_api_key(
        self,
        provider: ProviderName,
        api_key_override: str | None,
    ) -> str:
        override = (api_key_override or "").strip()
        if override:
            return override
        configured = self.settings.get_api_key(provider)
        if configured:
            return configured
        raise RuntimeError(f"No API key configured for provider '{provider}'.")

    def complete(
        self,
        tier: TierName,
        system: str,
        messages: list[dict[str, str]],
        api_key_override: str | None = None,
        provider_override: ProviderName | None = None,
    ) -> LLMResponse:
        """Execute a completion against the resolved provider without leaking secrets."""
        provider = self.resolve_provider(
            provider_override=provider_override,
            api_key_override=api_key_override,
        )
        model = self.resolve_model(tier, provider)

        if provider == "fake":
            fake = self._fake_llm or FakeLLM()
            return fake.complete(
                tier=tier,
                system=system,
                messages=messages,
                model=model,
                provider="fake",
            )

        api_key = self._resolve_api_key(provider, api_key_override)
        try:
            if provider == "google":
                return self._complete_google(
                    model=model, system=system, messages=messages, api_key=api_key
                )
            if provider == "groq":
                return self._complete_groq(
                    model=model, system=system, messages=messages, api_key=api_key
                )
            if provider == "openai":
                return self._complete_openai(
                    model=model, system=system, messages=messages, api_key=api_key
                )
        except Exception as exc:
            safe_msg = _redact_secret(str(exc), api_key_override, api_key)
            logger.warning(
                "LLM completion failed for provider=%s (%s)",
                provider,
                type(exc).__name__,
            )
            raise RuntimeError(
                f"LLM completion failed for provider '{provider}': {safe_msg}"
            ) from None

        raise RuntimeError(f"Unsupported LLM provider: {provider}")

    def _complete_google(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, str]],
        api_key: str,
    ) -> LLMResponse:
        client = google_genai.Client(api_key=api_key)
        contents: list[str] = []
        for msg in messages:
            role = msg.get("role", "user").strip().lower()
            content = msg.get("content", "")
            if role == "assistant":
                contents.append(f"Assistant:\n{content}")
            else:
                contents.append(content)
        prompt_payload = "\n\n".join(contents)
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.1,
        )
        response = client.models.generate_content(
            model=model,
            contents=prompt_payload,
            config=config,
        )
        text = getattr(response, "text", None) or ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        return LLMResponse(
            text=str(text),
            model=model,
            provider="google",
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
        )

    def _complete_groq(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, str]],
        api_key: str,
    ) -> LLMResponse:
        client = groq.Groq(api_key=api_key, timeout=self.settings.request_timeout_seconds)
        chat_messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        chat_messages.extend(
            {"role": m.get("role", "user"), "content": m.get("content", "")} for m in messages
        )
        response = client.chat.completions.create(
            model=model,
            messages=chat_messages,  # type: ignore[arg-type]
            temperature=0.1,
        )
        choices = getattr(response, "choices", []) or []
        text = ""
        if choices:
            message_obj = getattr(choices[0], "message", None)
            text = str(getattr(message_obj, "content", "") or "")
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return LLMResponse(
            text=text,
            model=model,
            provider="groq",
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
        )

    def _complete_openai(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, str]],
        api_key: str,
    ) -> LLMResponse:
        client = openai.OpenAI(api_key=api_key, timeout=self.settings.request_timeout_seconds)
        chat_messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        chat_messages.extend(
            {"role": m.get("role", "user"), "content": m.get("content", "")} for m in messages
        )
        response = client.chat.completions.create(
            model=model,
            messages=chat_messages,  # type: ignore[arg-type]
            temperature=0.1,
        )
        choices = getattr(response, "choices", []) or []
        text = ""
        if choices:
            message_obj = getattr(choices[0], "message", None)
            text = str(getattr(message_obj, "content", "") or "")
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return LLMResponse(
            text=text,
            model=model,
            provider="openai",
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
        )


__all__ = ["FakeLLM", "LLMResponse", "LLMRouter", "TierName"]
