"""Deterministic provider doubles used by API tests.

These are intentionally fake: no model weights are downloaded and no Gemini
request is made.  They let route/pipeline tests exercise real SQL, routing and
serialisation while keeping the suite hermetic.
"""

from __future__ import annotations

import hashlib
import math

from app.rag.embedding_provider import BaseEmbeddingProvider
from app.rag.llm_provider import LLMProvider, LLMResponse


class DeterministicEmbeddingProvider(BaseEmbeddingProvider):
    """Hash-based embeddings with the production dimension (384)."""

    def __init__(self) -> None:
        super().__init__(model_name="test/deterministic", dimension=384)

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Query text must not be empty")
        return self._vector(text)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < self.dimension:
            digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            values.extend(byte / 255.0 for byte in digest)
            counter += 1
        values = values[: self.dimension]
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]


class StubLLMProvider(LLMProvider):
    """Deterministic answer provider for route/pipeline tests."""

    def __init__(self, answer: str = "The evidence supports this answer [1].") -> None:
        self.answer = answer
        self.calls: list[tuple[str, str | None]] = []

    @property
    def provider_name(self) -> str:
        return "test"

    @property
    def model_name(self) -> str:
        return "test-llm"

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
    ) -> LLMResponse:
        self.calls.append((prompt, system_instruction))
        return LLMResponse(
            text=self.answer,
            provider=self.provider_name,
            model=self.model_name,
            usage={"promptTokenCount": len(prompt.split())},
            finish_reason="STOP",
        )


__all__ = ["DeterministicEmbeddingProvider", "StubLLMProvider"]
