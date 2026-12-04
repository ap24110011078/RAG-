"""Hybrid retrieval primitives without fusion (T048).

Provides two independent retrievers over persisted child chunks:

* **Semantic** — cosine similarity via pgvector's ``<=>`` operator on
  PostgreSQL; a Python cosine fallback keeps SQLite/tests functional.
* **Keyword** — PostgreSQL full-text search (``to_tsvector`` /
  ``plainto_tsquery`` / ``ts_rank``); a portable case-insensitive term matcher
  is used on other dialects.

Both paths apply the same authorization/document scope and metadata filters and
return the same :class:`RetrievedChunk` structure.  Reciprocal Rank Fusion of
the two ranked lists is deliberately left to :mod:`app.rag.hybrid_ranker`
(T049).
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Select, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.models import Document, DocumentChunk
from app.rag.embedding_provider import EmbeddingProvider, get_embedding_provider

logger = get_logger(__name__)

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_LIMIT = 200


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Scope and metadata constraints applied to every retrieval path."""

    user_id: uuid.UUID | str
    document_ids: Sequence[uuid.UUID | str] | None = None
    filename: str | None = None
    heading: str | None = None
    page_number: int | None = None
    document_type: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One scored chunk returned by a retriever."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_text: str
    score: float
    source: str
    section_id: uuid.UUID | None = None
    page_number: int | None = None
    heading: str | None = None
    filename: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentRetriever:
    """Semantic and keyword retrieval over ``DocumentChunk`` rows.

    Args:
        db: Active async session.
        embedding_provider: Provider used for query vectors.  Defaults to the
            configured provider (BAAI/bge-small-en-v1.5).
        candidate_limit: Maximum rows fetched before metadata post-filtering.
        native_vector_search: Override pgvector usage.  ``None`` auto-detects
            PostgreSQL from the session's bind; tests using SQLite set False.
    """

    def __init__(
        self,
        db: AsyncSession,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
        native_vector_search: bool | None = None,
    ) -> None:
        if candidate_limit <= 0:
            raise ValueError("candidate_limit must be positive")
        self.db = db
        self.embedding_provider = embedding_provider or get_embedding_provider()
        self.candidate_limit = candidate_limit
        self._native_vector_search = native_vector_search

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    async def retrieve_semantic(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievedChunk]:
        """Return the most semantically similar chunks for ``query``."""
        self._validate_query(query)
        top_k = self._validate_top_k(top_k)
        query_vector = self.embedding_provider.embed_query(query)

        if self._use_native_vector():
            rows = await self._semantic_sql(query_vector, filters)
        else:
            rows = await self._semantic_python(query_vector, filters)

        rows = [row for row in rows if _matches_metadata(row, filters)]
        rows.sort(key=lambda row: row.score, reverse=True)
        return rows[:top_k]

    async def retrieve_keyword(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievedChunk]:
        """Return chunks matching query terms, ranked by textual relevance."""
        self._validate_query(query)
        top_k = self._validate_top_k(top_k)

        if self._use_native_vector():
            rows = await self._keyword_sql(query, filters)
        else:
            rows = await self._keyword_python(query, filters)

        rows = [row for row in rows if _matches_metadata(row, filters)]
        rows.sort(key=lambda row: row.score, reverse=True)
        return rows[:top_k]

    async def retrieve_all(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        top_k: int = DEFAULT_TOP_K,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Return ``(semantic_results, keyword_results)`` without fusion."""
        semantic = await self.retrieve_semantic(query, filters=filters, top_k=top_k)
        keyword = await self.retrieve_keyword(query, filters=filters, top_k=top_k)
        return semantic, keyword

    # ------------------------------------------------------------------ #
    # Query construction                                                  #
    # ------------------------------------------------------------------ #

    def _base_query(self, filters: RetrievalFilters) -> Select[Any]:
        stmt: Select[Any] = select(DocumentChunk).join(
            Document, DocumentChunk.document_id == Document.id
        )
        # Authorization and lifecycle scoping: only chunks from non-deleted
        # documents owned by the requesting user are ever visible.
        stmt = stmt.where(
            Document.owner_id == _as_uuid(filters.user_id, "user_id")
        ).where(Document.deleted_at.is_(None))

        if filters.document_ids is not None:
            ids = [_as_uuid(value, "document_id") for value in filters.document_ids]
            stmt = stmt.where(DocumentChunk.document_id.in_(ids))
        if filters.filename:
            stmt = stmt.where(DocumentChunk.filename == filters.filename)
        if filters.heading:
            stmt = stmt.where(DocumentChunk.heading.ilike(f"%{filters.heading}%"))
        if filters.page_number is not None:
            stmt = stmt.where(DocumentChunk.page_number == filters.page_number)
        if filters.document_type:
            stmt = stmt.where(DocumentChunk.document_type == filters.document_type)
        return stmt

    async def _semantic_sql(
        self,
        query_vector: Sequence[float],
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        distance = DocumentChunk.embedding.cosine_distance(list(query_vector))
        stmt = (
            self._base_query(filters)
            .add_columns(distance.label("distance"))
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(distance.asc())
            .limit(self.candidate_limit)
        )
        rows = (await self.db.execute(stmt)).all()
        results: list[RetrievedChunk] = []
        for chunk, raw_distance in rows:
            try:
                dist = float(raw_distance)
            except (TypeError, ValueError):
                continue
            score = min(1.0, max(0.0, 1.0 - dist))
            results.append(_to_result(chunk, score, "semantic"))
        return results

    async def _semantic_python(
        self,
        query_vector: Sequence[float],
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        stmt = (
            self._base_query(filters)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(DocumentChunk.chunk_order.asc())
            .limit(self.candidate_limit)
        )
        chunks = list((await self.db.execute(stmt)).scalars().all())
        results: list[RetrievedChunk] = []
        for chunk in chunks:
            if not chunk.embedding:
                continue
            score = _cosine_similarity(query_vector, chunk.embedding)
            results.append(_to_result(chunk, score, "semantic"))
        return results

    async def _keyword_sql(
        self,
        query: str,
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        document_vector = func.to_tsvector("english", DocumentChunk.chunk_text)
        query_expression = func.plainto_tsquery("english", query)
        rank = func.ts_rank(document_vector, query_expression)
        stmt = (
            self._base_query(filters)
            .add_columns(rank.label("rank"))
            .where(document_vector.op("@@")(query_expression))
            .order_by(rank.desc())
            .limit(self.candidate_limit)
        )
        rows = (await self.db.execute(stmt)).all()
        return [
            _to_result(chunk, float(raw_rank), "keyword")
            for chunk, raw_rank in rows
            if raw_rank is not None
        ]

    async def _keyword_python(
        self,
        query: str,
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        terms = _keyword_terms(query)
        if not terms:
            return []
        conditions = [
            func.lower(DocumentChunk.chunk_text).contains(term.lower()) for term in terms
        ]
        stmt = (
            self._base_query(filters)
            .where(or_(*conditions))
            .order_by(DocumentChunk.chunk_order.asc())
            .limit(self.candidate_limit)
        )
        chunks = list((await self.db.execute(stmt)).scalars().all())
        results = [
            _to_result(chunk, _term_score(chunk.chunk_text, terms), "keyword")
            for chunk in chunks
        ]
        return [row for row in results if row.score > 0]

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _use_native_vector(self) -> bool:
        if self._native_vector_search is not None:
            return self._native_vector_search
        try:
            if hasattr(self.db, "get_bind"):
                bind = self.db.get_bind()
            else:  # tests use FakeAsyncSession over a sync SQLite session
                bind = self.db.sync_session.get_bind()
            return bind.dialect.name == "postgresql"
        except Exception:  # pragma: no cover - defensive for detached sessions
            logger.debug("retrieval_dialect_detection_failed", exc_info=True)
            return False

    @staticmethod
    def _validate_query(query: str) -> None:
        if not query or not query.strip():
            raise ValueError("Retrieval query must not be empty")

    @staticmethod
    def _validate_top_k(top_k: int) -> int:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        return top_k


def _as_uuid(value: uuid.UUID | str, field_name: str) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name}: {value!r}") from exc


def _to_result(chunk: DocumentChunk, score: float, source: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        chunk_text=chunk.chunk_text,
        score=score,
        source=source,
        section_id=chunk.section_id,
        page_number=chunk.page_number,
        heading=chunk.heading,
        filename=chunk.filename,
        metadata=dict(chunk.chunk_metadata or {}),
    )


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_left * norm_right)))


def _keyword_terms(query: str) -> list[str]:
    return sorted({term for term in re.findall(r"\w+", query.lower()) if len(term) > 2})


def _term_score(text: str, terms: Sequence[str]) -> float:
    lowered = text.lower()
    return float(sum(lowered.count(term) for term in terms))


def _matches_metadata(result: RetrievedChunk, filters: RetrievalFilters) -> bool:
    """Apply JSON metadata constraints that cannot be portably expressed in SQL."""
    for key, expected in filters.metadata.items():
        if key not in result.metadata:
            return False
        actual = result.metadata[key]
        if isinstance(expected, (list, tuple, set)):
            candidates = actual if isinstance(actual, (list, tuple, set)) else [actual]
            if not any(candidate in expected for candidate in candidates):
                return False
        elif isinstance(actual, (list, tuple, set)):
            if expected not in actual:
                return False
        elif actual != expected:
            return False
    return True


__all__ = [
    "DEFAULT_TOP_K",
    "DocumentRetriever",
    "RetrievedChunk",
    "RetrievalFilters",
]
