"""Unit tests for the embedding provider abstraction (T039).

These tests exercise the contract only — no BAAI model, no network, no GPU.
The concrete provider is delivered by T040 and must satisfy the same suite.
"""

from __future__ import annotations

import math

import pytest

from app.core.config import settings
from app.rag.embedding_provider import (
    BGE_QUERY_INSTRUCTION,
    BGE_SMALL_MODEL_NAME,
    DEFAULT_EMBEDDING_DIMENSION,
    BaseEmbeddingProvider,
    BgeEmbeddingProvider,
    EmbeddingDimensionError,
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingProviderNotFoundError,
    available_embedding_providers,
    get_embedding_provider,
    register_embedding_provider,
    unregister_embedding_provider,
)


class DummyProvider(BaseEmbeddingProvider):
    """Deterministic provider used to test the shared base behaviour."""

    def __init__(
        self,
        *,
        model_name: str = "dummy/model",
        dimension: int = 4,
        batch_size: int = 2,
        value: float = 0.5,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dimension=dimension,
            batch_size=batch_size,
        )
        self.value = value
        self.batches: list[list[str]] = []

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [[self.value] * self.dimension for _ in texts]


class BrokenLengthProvider(DummyProvider):
    """Provider that drops a vector, violating the one-vector-per-input contract."""

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * self.dimension for _ in texts[:-1]]


class WrongDimensionProvider(DummyProvider):
    """Provider that returns vectors of the wrong size."""

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * (self.dimension + 1) for _ in texts]


class NonFiniteProvider(DummyProvider):
    """Provider that emits NaN/Inf values."""

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[float("nan")] * self.dimension for _ in texts]


def test_default_dimension_matches_pgvector_column() -> None:
    assert DEFAULT_EMBEDDING_DIMENSION == 384


def test_abstract_provider_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        EmbeddingProvider()  # type: ignore[abstract]


def test_base_provider_requires_embed_batch_implementation() -> None:
    with pytest.raises(TypeError):
        BaseEmbeddingProvider(model_name="x", dimension=4)  # type: ignore[abstract]


def test_base_provider_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="model_name"):
        DummyProvider(model_name="")
    with pytest.raises(ValueError, match="dimension"):
        DummyProvider(dimension=0)
    with pytest.raises(ValueError, match="batch_size"):
        DummyProvider(batch_size=0)


def test_provider_exposes_name_and_dimension() -> None:
    provider = DummyProvider(model_name="baai/test", dimension=8)

    assert provider.model_name == "baai/test"
    assert provider.dimension == 8
    assert isinstance(provider, EmbeddingProvider)


def test_embed_texts_preserves_order_and_batches_inputs() -> None:
    provider = DummyProvider(dimension=3, batch_size=2, value=0.25)

    vectors = provider.embed_texts(["one", "two", "three"])

    assert vectors == [[0.25, 0.25, 0.25]] * 3
    assert provider.batches == [["one", "two"], ["three"]]


def test_embed_texts_returns_empty_list_for_empty_input() -> None:
    provider = DummyProvider()

    assert provider.embed_texts([]) == []
    assert provider.batches == []


def test_embed_documents_is_an_alias_for_embed_texts() -> None:
    provider = DummyProvider(dimension=2)

    assert provider.embed_documents(["chunk"]) == provider.embed_texts(["chunk"])


def test_embed_texts_rejects_blank_inputs() -> None:
    provider = DummyProvider()

    with pytest.raises(ValueError, match="non-empty"):
        provider.embed_texts(["valid", "   "])
    with pytest.raises(ValueError, match="non-empty"):
        provider.embed_texts([""])


def test_embed_texts_detects_missing_vectors() -> None:
    provider = BrokenLengthProvider(dimension=2, batch_size=4)

    with pytest.raises(EmbeddingDimensionError, match="returned 2 vectors for 3"):
        provider.embed_texts(["a", "b", "c"])


def test_embed_texts_detects_wrong_dimension() -> None:
    provider = WrongDimensionProvider(dimension=2)

    with pytest.raises(EmbeddingDimensionError, match="dimension 3; expected 2"):
        provider.embed_texts(["chunk"])


def test_embed_texts_detects_non_finite_values() -> None:
    provider = NonFiniteProvider(dimension=2)

    with pytest.raises(EmbeddingDimensionError, match="non-finite"):
        provider.embed_texts(["chunk"])


def test_embed_query_returns_single_vector() -> None:
    provider = DummyProvider(dimension=2, value=1.0)

    assert provider.embed_query("what is the policy?") == [1.0, 1.0]


def test_embed_query_rejects_blank_query() -> None:
    provider = DummyProvider()

    with pytest.raises(ValueError, match="must not be empty"):
        provider.embed_query("   ")


def test_embed_query_surfaces_empty_provider_result(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = DummyProvider(dimension=2)
    monkeypatch.setattr(provider, "embed_texts", lambda texts: [])

    with pytest.raises(EmbeddingProviderError, match="no vector"):
        provider.embed_query("query")


def test_registry_registers_and_resolves_provider() -> None:
    name = "test/registry-provider"
    register_embedding_provider(
        name,
        lambda **kwargs: DummyProvider(model_name=name, **kwargs),
    )
    try:
        assert name in available_embedding_providers()
        provider = get_embedding_provider(name, dimension=6)
        assert isinstance(provider, DummyProvider)
        assert provider.model_name == name
        assert provider.dimension == 6
    finally:
        assert unregister_embedding_provider(name) is True


def test_registry_resolves_configured_default_model() -> None:
    name = settings.embedding_model
    # T040 registers the built-in BAAI provider on import.
    assert name in available_embedding_providers()

    provider = get_embedding_provider()
    assert provider.model_name == name


def test_registry_rejects_unknown_provider() -> None:
    with pytest.raises(EmbeddingProviderNotFoundError, match="No embedding provider"):
        get_embedding_provider("definitely/not-registered")


def test_registry_requires_explicit_replace() -> None:
    name = "test/duplicate-provider"
    register_embedding_provider(name, lambda **_: DummyProvider())
    try:
        with pytest.raises(ValueError, match="already registered"):
            register_embedding_provider(name, lambda **_: DummyProvider())
    finally:
        unregister_embedding_provider(name)


def test_registry_allows_explicit_replacement() -> None:
    name = "test/replaced-provider"
    register_embedding_provider(name, lambda **_: DummyProvider(model_name="first"))
    try:
        register_embedding_provider(
            name,
            lambda **_: DummyProvider(model_name="second"),
            replace=True,
        )
        provider = get_embedding_provider(name)
        assert provider.model_name == "second"
    finally:
        unregister_embedding_provider(name)


def test_registry_rejects_blank_names() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        register_embedding_provider("  ", lambda **_: DummyProvider())


def test_unregister_returns_false_for_unknown_name() -> None:
    assert unregister_embedding_provider("test/never-registered") is False


def test_vectors_are_returned_as_plain_finite_floats() -> None:
    provider = DummyProvider(dimension=2, value=1)

    (vector,) = provider.embed_texts(["chunk"])

    assert all(isinstance(value, float) and math.isfinite(value) for value in vector)


# --------------------------------------------------------------------------- #
# T040 — concrete BAAI/bge-small-en-v1.5 provider                             #
# --------------------------------------------------------------------------- #


class FakeSentenceTransformer:
    """Minimal stand-in for a sentence-transformers model.

    It records every ``encode`` call and returns deterministic vectors so no
    model download, torch import, or network access happens during tests.
    """

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        self.dimension = dimension
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def encode(self, texts: list[str], **kwargs: object) -> list[list[float]]:
        self.calls.append((list(texts), dict(kwargs)))
        return [[0.01 * (index + 1)] * self.dimension for index in range(len(texts))]


def test_bge_provider_is_registered_as_default() -> None:
    assert BGE_SMALL_MODEL_NAME == "BAAI/bge-small-en-v1.5"
    assert BGE_SMALL_MODEL_NAME in available_embedding_providers()

    provider = get_embedding_provider(BGE_SMALL_MODEL_NAME)

    assert isinstance(provider, BgeEmbeddingProvider)
    assert provider.model_name == BGE_SMALL_MODEL_NAME
    assert provider.dimension == 384


def test_bge_provider_is_lazy_and_caches_the_model() -> None:
    fake = FakeSentenceTransformer(dimension=384)
    factory_calls: list[str] = []

    def factory(model_name: str) -> FakeSentenceTransformer:
        factory_calls.append(model_name)
        return fake

    provider = BgeEmbeddingProvider(model_factory=factory)
    assert factory_calls == [], "model must not load at construction time"

    provider.embed_texts(["first"])
    provider.embed_texts(["second"])

    assert factory_calls == [BGE_SMALL_MODEL_NAME]
    assert len(fake.calls) == 2


def test_bge_provider_normalizes_and_batches_ingestion_texts() -> None:
    fake = FakeSentenceTransformer(dimension=384)
    provider = BgeEmbeddingProvider(batch_size=2, model_factory=lambda _: fake)

    vectors = provider.embed_documents(["one", "two", "three"])

    assert len(vectors) == 3
    assert [len(vector) for vector in vectors] == [384, 384, 384]
    batched_inputs = [call[0] for call in fake.calls]
    assert batched_inputs == [["one", "two"], ["three"]]
    for _, kwargs in fake.calls:
        assert kwargs["normalize_embeddings"] is True
        assert kwargs["batch_size"] == 2
        assert kwargs["convert_to_numpy"] is True
        assert kwargs["show_progress_bar"] is False


def test_bge_provider_applies_query_instruction_only_to_queries() -> None:
    fake = FakeSentenceTransformer(dimension=384)
    provider = BgeEmbeddingProvider(model_factory=lambda _: fake)

    provider.embed_query("  what is the policy?  ")
    provider.embed_texts(["indexed passage"])

    query_call, passage_call = fake.calls
    assert query_call[0] == [BGE_QUERY_INSTRUCTION + "what is the policy?"]
    assert passage_call[0] == ["indexed passage"]


def test_bge_provider_wraps_model_inference_failures() -> None:
    class ExplodingModel:
        def encode(self, texts: list[str], **kwargs: object) -> list[list[float]]:
            raise RuntimeError("CUDA out of memory")

    provider = BgeEmbeddingProvider(model_factory=lambda _: ExplodingModel())

    with pytest.raises(EmbeddingProviderError, match="failed during inference"):
        provider.embed_texts(["chunk"])
