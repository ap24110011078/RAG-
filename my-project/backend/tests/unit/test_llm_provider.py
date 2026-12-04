"""Mocked tests for the LLM abstraction and Gemini provider (T051)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.rag.llm_provider import (
    GeminiProvider,
    LLMConfigurationError,
    LLMProviderError,
    LLMResponseError,
    available_llm_providers,
    get_llm_provider,
)


def _provider(
    handler: httpx.MockTransport,
    *,
    api_key: str = "test-secret-key",
    model: str = "gemini-test",
) -> tuple[GeminiProvider, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=handler)
    return (
        GeminiProvider(
            api_key=api_key,
            model=model,
            base_url="https://example.test/v1beta",
            temperature=0.1,
            max_output_tokens=128,
            timeout_seconds=5,
            client=client,
        ),
        client,
    )


@pytest.mark.asyncio
async def test_gemini_generate_sends_grounded_payload_and_parses_answer() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Revenue grew by 10% [1]."},
                                {"text": "See the appendix [2]."},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12},
            },
        )

    provider, client = _provider(httpx.MockTransport(handler))
    try:
        response = await provider.generate(
            "Question: revenue?",
            system_instruction="Answer only from evidence.",
        )
    finally:
        await client.aclose()

    assert response.text == "Revenue grew by 10% [1].\nSee the appendix [2]."
    assert response.provider == "gemini"
    assert response.model == "gemini-test"
    assert response.finish_reason == "STOP"
    assert response.usage["promptTokenCount"] == 50

    assert captured["url"] == (
        "https://example.test/v1beta/models/gemini-test:generateContent"
    )
    assert captured["headers"]["x-goog-api-key"] == "test-secret-key"
    assert captured["body"]["contents"][0]["parts"][0]["text"] == "Question: revenue?"
    assert captured["body"]["systemInstruction"]["parts"][0]["text"] == (
        "Answer only from evidence."
    )
    assert captured["body"]["generationConfig"] == {
        "temperature": 0.1,
        "maxOutputTokens": 128,
    }


@pytest.mark.asyncio
async def test_gemini_requires_api_key_only_when_generating() -> None:
    provider = GeminiProvider(api_key="", model="gemini-test")

    assert provider.model_name == "gemini-test"
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        await provider.generate("Question")


@pytest.mark.asyncio
async def test_gemini_surfaces_http_errors_without_leaking_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "Quota exceeded"}},
        )

    provider, client = _provider(httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMProviderError, match="HTTP 429: Quota exceeded") as exc:
            await provider.generate("Question")
    finally:
        await client.aclose()

    assert "test-secret-key" not in str(exc.value)


@pytest.mark.asyncio
async def test_gemini_wraps_network_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider, client = _provider(httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMProviderError, match="request failed"):
            await provider.generate("Question")
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": []},
        {"candidates": [{"content": {"parts": []}}]},
        {"candidates": [{"content": {"parts": [{"text": "   "}]}}]},
    ],
)
async def test_gemini_rejects_unusable_responses(payload: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    provider, client = _provider(httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMResponseError):
            await provider.generate("Question")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_gemini_rejects_non_json_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    provider, client = _provider(httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMResponseError, match="non-JSON"):
            await provider.generate("Question")
    finally:
        await client.aclose()


def test_gemini_registry_is_available() -> None:
    provider = get_llm_provider("gemini", api_key="key", model="gemini-test")

    assert "gemini" in available_llm_providers()
    assert provider.provider_name == "gemini"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model": ""}, "model"),
        ({"base_url": ""}, "base URL"),
        ({"max_output_tokens": 0}, "max_output_tokens"),
        ({"timeout_seconds": 0}, "timeout"),
    ],
)
def test_gemini_validates_configuration(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(LLMConfigurationError, match=message):
        GeminiProvider(api_key="key", **kwargs)
