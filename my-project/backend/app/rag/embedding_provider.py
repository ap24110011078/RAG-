"""Embedding provider abstraction and BAAI/bge-small-en-v1.5 implementation.

Ingestion (chunk embedding) and query-time retrieval must use the *same*
embedding implementation.  This module defines that contract plus reusable
base behaviour (batching and dimension validation), a small registry so a
concrete model can be plugged in without changing callers, and the initial
``BAAI/bge-small-en-v1.5`` provider (T040).

The provider is lazy: the underlying ``sentence-transformers`` model is only
loaded on the first inference call, and the model factory can be injected for
tests so the suite never downloads model weights.  If the optional
``sentence-transformers`` dependency is missing, a clear
:class:`EmbeddingProviderError` is raised rather than silently degrading.
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from app.core.config import settings

# BAAI/bge-small-en-v1.5 and the pgvector column both use 384 dimensions.
DEFAULT_EMBEDDING_DIMENSION = 384

# BGE recommends an instruction prefix for short-query -> passage retrieval.
# It is applied only at query time; passages are embedded without a prefix.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingProviderError(RuntimeError):
    """Base error for embedding provider configuration/runtime failures."""


class EmbeddingProviderNotFoundError(EmbeddingProviderError):
    """Raised when no provider is registered under the requested name."""


class EmbeddingDimensionError(EmbeddingProviderError):
    """Raised when a provider returns vectors of the wrong shape/dimension."""


class EmbeddingProvider(ABC):
    """Interface implemented by all embedding backends.

    Implementations must be thread/process safe for read-only inference because
    the Celery worker may call them concurrently across worker processes.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Stable model identifier persisted alongside each embedding."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by this provider."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving input order.

        Args:
            texts: Non-empty sequence of documents/queries.

        Returns:
            One vector per input text.

        Raises:
            EmbeddingDimensionError: If a returned vector has the wrong size.
            EmbeddingProviderError: If inference fails.
        """

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string.

        The default implementation reuses :meth:`embed_texts`, guaranteeing
        ingestion/query symmetry.  Providers may override it for a specialised
        query prefix/instruction.
        """
        if not text or not text.strip():
            raise ValueError("Query text must not be empty")
        vectors = self.embed_texts([text])
        if not vectors:
            raise EmbeddingProviderError("Embedding provider returned no vector")
        return vectors[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Alias for :meth:`embed_texts` for ingestion call sites."""
        return self.embed_texts(texts)


class BaseEmbeddingProvider(EmbeddingProvider):
    """Shared batching + validation logic for concrete providers."""

    def __init__(
        self,
        *,
        model_name: str,
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        batch_size: int = 32,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must not be empty")
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._model_name = model_name
        self._dimension = dimension
        self.batch_size = batch_size

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = list(texts[offset : offset + self.batch_size])
            if any(not text or not text.strip() for text in batch):
                raise ValueError("Embedding input texts must be non-empty")
            produced = self._embed_batch(batch)
            if len(produced) != len(batch):
                raise EmbeddingDimensionError(
                    f"Provider '{self.model_name}' returned {len(produced)} vectors "
                    f"for {len(batch)} inputs"
                )
            for vector in produced:
                vectors.append(self._validate_vector(vector))

        return vectors

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch; concrete providers implement model inference here."""

    def _validate_vector(self, vector: Sequence[float]) -> list[float]:
        values = [float(value) for value in vector]
        if len(values) != self.dimension:
            raise EmbeddingDimensionError(
                f"Provider '{self.model_name}' returned dimension {len(values)}; "
                f"expected {self.dimension}"
            )
        if any(not math.isfinite(value) for value in values):
            raise EmbeddingDimensionError(
                f"Provider '{self.model_name}' returned a non-finite vector value"
            )
        return values


# ---------------------------------------------------------------------- #
# BAAI/bge-small-en-v1.5 provider (T040)                                  #
# ---------------------------------------------------------------------- #

BGE_SMALL_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# A model only needs ``encode`` for this provider; accepting any object lets
# tests inject a lightweight fake without installing sentence-transformers.
ModelFactory = Callable[[str], Any]


def _load_sentence_transformer(model_name: str) -> Any:
    """Instantiate a ``sentence_transformers.SentenceTransformer`` lazily.

    The heavy dependency and model weights are resolved here (never at import
    time) so importing the API/worker does not download models and unit tests
    can run without the optional dependency installed.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise EmbeddingProviderError(
            "sentence-transformers is required to use the BAAI embedding "
            "provider. Install the optional dependency and retry."
        ) from exc

    try:
        return SentenceTransformer(model_name)
    except Exception as exc:  # pragma: no cover - model download/runtime
        raise EmbeddingProviderError(
            f"Failed to load embedding model '{model_name}': {exc}"
        ) from exc


class BgeEmbeddingProvider(BaseEmbeddingProvider):
    """Sentence-transformers backed BAAI/bge-small-en-v1.5 provider.

    Vectors are L2-normalised on both ingestion and query paths so cosine
    similarity can be computed as an inner product in pgvector.  The model is
    loaded on first use and cached on the instance; ``model_factory`` can be
    injected to keep tests free of network/model downloads.
    """

    def __init__(
        self,
        *,
        model_name: str = BGE_SMALL_MODEL_NAME,
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        batch_size: int = 32,
        model_factory: ModelFactory | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dimension=dimension,
            batch_size=batch_size,
        )
        self._model_factory: ModelFactory = model_factory or _load_sentence_transformer
        self._normalize = normalize
        self._model: Any = None
        self._model_lock = threading.Lock()

    @property
    def normalize(self) -> bool:
        return self._normalize

    def _get_model(self) -> Any:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = self._model_factory(self.model_name)
        return self._model

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with the BGE retrieval instruction prefix.

        BGE models are trained to prepend an instruction for short queries but
        not for indexed passages; the prefix is therefore applied only here.
        """
        if not text or not text.strip():
            raise ValueError("Query text must not be empty")
        vectors = self.embed_texts([BGE_QUERY_INSTRUCTION + text.strip()])
        if not vectors:
            raise EmbeddingProviderError("Embedding provider returned no vector")
        return vectors[0]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        try:
            encoded = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:  # pragma: no cover - model runtime
            raise EmbeddingProviderError(
                f"Embedding model '{self.model_name}' failed during inference: {exc}"
            ) from exc

        return [self._coerce_vector(vector) for vector in encoded]

    @staticmethod
    def _coerce_vector(vector: Any) -> list[float]:
        # ``sentence-transformers`` returns numpy arrays; ``tolist`` keeps the
        # provider contract as plain floats while also accepting list-like fakes.
        tolist = getattr(vector, "tolist", None)
        values = tolist() if callable(tolist) else vector
        return [float(value) for value in values]


# ---------------------------------------------------------------------- #
# Provider registry                                                       #
# ---------------------------------------------------------------------- #

EmbeddingProviderFactory = Callable[..., EmbeddingProvider]

_REGISTRY: dict[str, EmbeddingProviderFactory] = {}


def register_embedding_provider(
    name: str,
    factory: EmbeddingProviderFactory,
    *,
    replace: bool = False,
) -> None:
    """Register a provider factory under ``name``.

    Args:
        name: Stable lookup key (typically the model identifier).
        factory: Callable returning an :class:`EmbeddingProvider`.
        replace: Allow overwriting an existing registration.

    Raises:
        ValueError: If ``name`` is empty or already registered without
            ``replace=True``.
    """
    if not name or not name.strip():
        raise ValueError("Provider name must not be empty")
    key = name.strip()
    if key in _REGISTRY and not replace:
        raise ValueError(f"Embedding provider '{key}' is already registered")
    _REGISTRY[key] = factory


def unregister_embedding_provider(name: str) -> bool:
    """Remove a provider registration; returns True when one was removed."""
    return _REGISTRY.pop(name.strip(), None) is not None


def available_embedding_providers() -> list[str]:
    """Return the sorted names of registered providers."""
    return sorted(_REGISTRY)


def get_embedding_provider(
    name: str | None = None,
    **kwargs: Any,
) -> EmbeddingProvider:
    """Instantiate a registered provider.

    Args:
        name: Registry key.  Defaults to ``settings.embedding_model`` so
            ingestion and retrieval resolve the same configured model.
        **kwargs: Forwarded to the registered factory.

    Raises:
        EmbeddingProviderNotFoundError: If ``name`` is not registered.  The
            built-in BAAI/bge-small-en-v1.5 provider is registered on import.
    """
    key = (name or settings.embedding_model).strip()
    factory = _REGISTRY.get(key)
    if factory is None:
        raise EmbeddingProviderNotFoundError(
            f"No embedding provider registered for '{key}'. "
            f"Available providers: {available_embedding_providers() or 'none'}"
        )
    return factory(**kwargs)


def _create_bge_provider(**kwargs: Any) -> EmbeddingProvider:
    """Factory for the built-in BAAI/bge-small-en-v1.5 provider."""
    return BgeEmbeddingProvider(**kwargs)


# Register the default provider so ingestion/retrieval resolve it with no extra
# wiring.  Registration is cheap and does not load the model.
register_embedding_provider(BGE_SMALL_MODEL_NAME, _create_bge_provider)


__all__ = [
    "BGE_QUERY_INSTRUCTION",
    "BGE_SMALL_MODEL_NAME",
    "DEFAULT_EMBEDDING_DIMENSION",
    "BaseEmbeddingProvider",
    "BgeEmbeddingProvider",
    "EmbeddingDimensionError",
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "EmbeddingProviderFactory",
    "EmbeddingProviderNotFoundError",
    "available_embedding_providers",
    "get_embedding_provider",
    "register_embedding_provider",
    "unregister_embedding_provider",
]
