"""Reciprocal Rank Fusion of semantic and keyword retrieval lists (T049).

The retrievers (T048) produce independent ranked lists.  This module combines
them with a standard RRF score::

    RRF(chunk) = Σ_source weight_source / (k + rank_source(chunk))

Ranking starts at 1, duplicates inside one list count once, and results are
sorted deterministically by score then identifier.  Either chunk-level or
document-level fusion can be selected.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from app.rag.retriever import RetrievedChunk

DEFAULT_RRF_K = 60


@dataclass(frozen=True, slots=True)
class RankerConfig:
    """Tunable RRF parameters."""

    k: int = DEFAULT_RRF_K
    semantic_weight: float = 1.0
    keyword_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.k < 0:
            raise ValueError("k must be non-negative")
        if self.semantic_weight < 0 or self.keyword_weight < 0:
            raise ValueError("retriever weights must be non-negative")


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """A chunk with its fused RRF score and per-retriever diagnostics."""

    chunk: RetrievedChunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    raw_scores: dict[str, float] = field(default_factory=dict)
    sources: tuple[str, ...] = ()

    @property
    def chunk_id(self) -> uuid.UUID:
        return self.chunk.chunk_id

    @property
    def document_id(self) -> uuid.UUID:
        return self.chunk.document_id


@dataclass(frozen=True, slots=True)
class RankedDocument:
    """A document-level RRF result with the best supporting chunk."""

    document_id: uuid.UUID
    score: float
    best_chunk: RetrievedChunk
    ranks: dict[str, int] = field(default_factory=dict)
    sources: tuple[str, ...] = ()


class HybridRanker:
    """Fuse semantic and keyword results using Reciprocal Rank Fusion."""

    def __init__(self, config: RankerConfig | None = None) -> None:
        self.config = config or RankerConfig()

    def fuse(
        self,
        semantic: list[RetrievedChunk] | None = None,
        keyword: list[RetrievedChunk] | None = None,
    ) -> list[RankedChunk]:
        """Fuse two ranked lists into a deterministic chunk ranking."""
        lists = (
            ("semantic", semantic or [], self.config.semantic_weight),
            ("keyword", keyword or [], self.config.keyword_weight),
        )
        accumulated: dict[uuid.UUID, _Accumulator] = {}

        for source, results, weight in lists:
            seen: set[uuid.UUID] = set()
            for rank, result in enumerate(results, start=1):
                if result.chunk_id in seen:
                    continue
                seen.add(result.chunk_id)
                entry = accumulated.setdefault(result.chunk_id, _Accumulator(chunk=result))
                entry.add(source, rank, result.score, weight, self.config.k)

        ranked = [entry.to_ranked_chunk() for entry in accumulated.values()]
        ranked.sort(key=_chunk_sort_key)
        return ranked

    def fuse_documents(
        self,
        semantic: list[RetrievedChunk] | None = None,
        keyword: list[RetrievedChunk] | None = None,
    ) -> list[RankedDocument]:
        """Fuse the same lists at document granularity.

        Every document contributes at most one rank per retriever (its best
        ranked chunk) and is represented by that chunk in the result.
        """
        document_lists: list[tuple[str, list[RetrievedChunk]]] = []
        for source, results in (
            ("semantic", semantic or []),
            ("keyword", keyword or []),
        ):
            best: dict[uuid.UUID, tuple[int, RetrievedChunk]] = {}
            for rank, result in enumerate(results, start=1):
                current = best.get(result.document_id)
                if current is None or rank < current[0]:
                    best[result.document_id] = (rank, result)
            document_lists.append(
                (
                    source,
                    [chunk for _rank, chunk in sorted(best.values(), key=lambda item: item[0])],
                )
            )

        # Reuse chunk-level fusion on the representative chunks.
        fused = HybridRanker(self.config).fuse(*[items for _source, items in document_lists])
        by_source = {
            source: {chunk.chunk_id: rank for rank, chunk in enumerate(items, start=1)}
            for source, items in document_lists
        }

        documents: dict[uuid.UUID, RankedDocument] = {}
        for item in fused:
            document_id = item.chunk.document_id
            ranks = {
                source: by_source[source][item.chunk_id]
                for source in ("semantic", "keyword")
                if item.chunk_id in by_source.get(source, {})
            }
            existing = documents.get(document_id)
            if existing is None or item.score > existing.score:
                documents[document_id] = RankedDocument(
                    document_id=document_id,
                    score=item.score,
                    best_chunk=item.chunk,
                    ranks=ranks,
                    sources=item.sources,
                )
        return sorted(
            documents.values(),
            key=lambda item: (-item.score, str(item.document_id)),
        )


@dataclass(slots=True)
class _Accumulator:
    chunk: RetrievedChunk
    score: float = 0.0
    ranks: dict[str, int] = field(default_factory=dict)
    raw_scores: dict[str, float] = field(default_factory=dict)

    def add(
        self,
        source: str,
        rank: int,
        raw_score: float,
        weight: float,
        k: int,
    ) -> None:
        self.score += weight / (k + rank)
        self.ranks[source] = rank
        self.raw_scores[source] = raw_score

    def to_ranked_chunk(self) -> RankedChunk:
        return RankedChunk(
            chunk=self.chunk,
            score=self.score,
            ranks=dict(self.ranks),
            raw_scores=dict(self.raw_scores),
            sources=tuple(source for source in ("semantic", "keyword") if source in self.ranks),
        )


def _chunk_sort_key(item: RankedChunk) -> tuple[float, str, str]:
    return (-item.score, str(item.chunk_id), str(item.document_id))


__all__ = [
    "DEFAULT_RRF_K",
    "HybridRanker",
    "RankedChunk",
    "RankedDocument",
    "RankerConfig",
]
