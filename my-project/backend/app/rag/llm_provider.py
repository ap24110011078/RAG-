"""LLM provider abstraction and Gemini implementation (T051).

Callers depend on :class:`LLMProvider`, never on Gemini's HTTP details.  The
initial provider uses Gemini's ``generateContent`` REST endpoint; model,
endpoint, generation parameters, timeout and API key are read from settings /
environment variables only.  API keys are sent in the ``x-goog-api-key``
header and never included in errors or logs.

The provider is mockable in tests by injecting an ``httpx.AsyncClient`` (for
example with ``httpx.MockTransport``) or by registering a fake provider.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from app.core.config import settings


class LLMProviderError(RuntimeError):
    """Base error for provider configuration/runtime failures."""


class LLMConfigurationError(LLMProviderError):
    """Raised when a provider is missing required configuration."""


class LLMResponseError(LLMProviderError):
    """Raised when a provider returns a malformed or empty response."""


class LLMProviderNotFoundError(LLMProviderError):
    """Raised when no provider is registered under the requested name."""


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalised text response from any LLM provider."""

    text: str
    provider: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Interface implemented by all answer-generation backends."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Stable provider identifier (for diagnostics/metadata)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
    ) -> LLMResponse:
        """Generate an answer for a fully-built prompt.

        Raises:
            LLMConfigurationError: Required configuration (such as an API key)
                is missing.
            LLMProviderError: The remote call failed.
            LLMResponseError: The response contained no usable answer text.
        """


class GeminiProvider(LLMProvider):
    """Gemini ``generateContent`` provider.

    Args:
        api_key: Gemini API key.  ``None`` resolves ``settings.gemini_api_key``.
        model: Gemini model name.  ``None`` resolves ``settings.gemini_model``.
        base_url: API base URL.  ``None`` resolves
            ``settings.gemini_api_base_url``.
        temperature: Sampling temperature.  ``None`` resolves settings.
        max_output_tokens: Output token cap.  ``None`` resolves settings.
        timeout_seconds: HTTP timeout.  ``None`` resolves settings.
        client: Optional pre-built async client.  Tests inject one backed by
            ``httpx.MockTransport``; production creates a short-lived client.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = settings.gemini_api_key if api_key is None else api_key
        self._model = (
            settings.gemini_model if model is None else model
        ).strip()
        self._base_url = (
            settings.gemini_api_base_url if base_url is None else base_url
        ).rstrip("/")
        self._temperature = (
            settings.gemini_temperature if temperature is None else temperature
        )
        self._max_output_tokens = (
            settings.gemini_max_output_tokens
            if max_output_tokens is None
            else max_output_tokens
        )
        self._timeout_seconds = (
            settings.gemini_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self._client = client
        if not self._model:
            raise LLMConfigurationError("Gemini model must not be empty")
        if not self._base_url:
            raise LLMConfigurationError("Gemini API base URL must not be empty")
        if self._max_output_tokens <= 0:
            raise LLMConfigurationError("Gemini max_output_tokens must be positive")
        if self._timeout_seconds <= 0:
            raise LLMConfigurationError("Gemini timeout must be positive")

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
    ) -> LLMResponse:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty")
        api_key = (self._api_key or "").strip()
        if not api_key:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the environment."
            )

        payload = self._request_body(prompt.strip(), system_instruction)
        url = (
            f"{self._base_url}/models/{quote(self._model, safe='')}"
            ":generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        try:
            if self._client is not None:
                response = await self._client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(
                    timeout=self._timeout_seconds
                ) as client:
                    response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"Gemini API request failed for model '{self._model}'"
            ) from exc

        if response.status_code >= 400:
            detail = _error_detail(response)
            suffix = f": {detail}" if detail else ""
            raise LLMProviderError(
                f"Gemini API returned HTTP {response.status_code}{suffix}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMResponseError("Gemini API returned non-JSON content") from exc
        if not isinstance(body, Mapping):
            raise LLMResponseError("Gemini API returned an unexpected response shape")

        return self._parse_response(body)

    def _request_body(
        self,
        prompt: str,
        system_instruction: str | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": self._max_output_tokens,
            },
        }
        if system_instruction and system_instruction.strip():
            body["systemInstruction"] = {
                "parts": [{"text": system_instruction.strip()}]
            }
        return body

    def _parse_response(self, body: Mapping[str, Any]) -> LLMResponse:
        feedback = body.get("promptFeedback")
        if isinstance(feedback, Mapping) and feedback.get("blockReason"):
            raise LLMResponseError(
                f"Gemini blocked the prompt: {feedback.get('blockReason')}"
            )

        candidates = body.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMResponseError("Gemini returned no answer candidates")
        candidate = candidates[0]
        if not isinstance(candidate, Mapping):
            raise LLMResponseError("Gemini returned a malformed candidate")

        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, Mapping) else None
        if not isinstance(parts, list):
            raise LLMResponseError("Gemini candidate contained no content parts")

        text_parts: list[str] = []
        for part in parts:
            if isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    text_parts.append(text.strip())
        answer = "\n".join(text_parts).strip()
        if not answer:
            raise LLMResponseError("Gemini returned an empty answer")

        usage = body.get("usageMetadata")
        finish_reason = candidate.get("finishReason")
        return LLMResponse(
            text=answer,
            provider=self.provider_name,
            model=self._model,
            usage=dict(usage) if isinstance(usage, Mapping) else {},
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            raw_metadata={"candidate_count": len(candidates)},
        )


# ---------------------------------------------------------------------- #
# Provider registry                                                       #
# ---------------------------------------------------------------------- #

LLMProviderFactory = Callable[..., LLMProvider]

_REGISTRY: dict[str, LLMProviderFactory] = {}


def register_llm_provider(
    name: str,
    factory: LLMProviderFactory,
    *,
    replace: bool = False,
) -> None:
    """Register a provider factory under ``name``."""
    if not name or not name.strip():
        raise ValueError("Provider name must not be empty")
    key = name.strip().lower()
    if key in _REGISTRY and not replace:
        raise ValueError(f"LLM provider '{key}' is already registered")
    _REGISTRY[key] = factory


def unregister_llm_provider(name: str) -> bool:
    """Remove a provider registration; returns True when one was removed."""
    return _REGISTRY.pop(name.strip().lower(), None) is not None


def available_llm_providers() -> list[str]:
    """Return the sorted names of registered providers."""
    return sorted(_REGISTRY)


def get_llm_provider(name: str | None = None, **kwargs: Any) -> LLMProvider:
    """Instantiate a registered provider from settings or an explicit name."""
    key = (name or settings.llm_provider).strip().lower()
    factory = _REGISTRY.get(key)
    if factory is None:
        raise LLMProviderNotFoundError(
            f"No LLM provider registered for '{key}'. "
            f"Available providers: {available_llm_providers() or 'none'}"
        )
    return factory(**kwargs)


def _create_gemini_provider(**kwargs: Any) -> LLMProvider:
    return GeminiProvider(**kwargs)


register_llm_provider("gemini", _create_gemini_provider)


def _error_detail(response: httpx.Response) -> str:
    """Extract a short error message without ever echoing request headers."""
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, Mapping):
        return ""
    error = body.get("error")
    if isinstance(error, Mapping):
        message = error.get("message")
        if isinstance(message, str):
            return message[:300]
    return ""


__all__ = [
    "GeminiProvider",
    "LLMConfigurationError",
    "LLMProvider",
    "LLMProviderError",
    "LLMProviderFactory",
    "LLMProviderNotFoundError",
    "LLMResponse",
    "LLMResponseError",
    "available_llm_providers",
    "get_llm_provider",
    "register_llm_provider",
    "unregister_llm_provider",
]
