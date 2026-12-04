"""Deterministic citation construction for grounded answers (T050).

Retrieval returns :class:`~app.rag.retriever.RetrievedChunk` objects; fusion
wraps them in :class:`~app.rag.hybrid_ranker.RankedChunk`.  Both carry the
source metadata the answer UI needs (document, filename, page, heading,
section and chunk identifier).  This module turns either shape into stable,
ordered citations without calling an LLM, so citation traceability does not
depend on provider output.

The builders are intentionally pure: the same evidence sequence always
produces the same citation numbers and text.  Duplicate chunk identifiers are
collapsed, preserving the order in which the retriever/ranker supplied them.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.rag.hybrid_ranker import RankedChunk
from app.rag.retriever import RetrievedChunk

DEFAULT_SNIPPET_CHARS = 320
DEFAULT_MAX_CITATIONS = 20

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Citation:
    """A numbered, traceable source pointer for one evidence chunk."""

    index: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str | None = None
    page_number: int | None = None
    section_id: uuid.UUID | None = None
    heading: str | None = None
    snippet: str = ""
    score: float | None = None
    sources: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Inline citation label used in prompts and rendered answers."""
        return f"[{self.index}]"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation for API responses and message metadata."""
        return {
            "index": self.index,
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "filename": self.filename,
            "page_number": self.page_number,
            "section_id": str(self.section_id) if self.section_id else None,
            "heading": self.heading,
            "snippet": self.snippet,
            "score": self.score,
            "sources": list(self.sources),
            "metadata": dict(self.metadata),
        }


def build_citations(
    evidence: Sequence[RetrievedChunk | RankedChunk],
    *,
    max_citations: int = DEFAULT_MAX_CITATIONS,
    snippet_chars: int = DEFAULT_SNIPPET_CHARS,
) -> list[Citation]:
    """Build ordered citations from retrieved or ranked evidence.

    Args:
        evidence: Retriever results or ranker wrappers, best-first.
        max_citations: Upper bound on returned citations (must be positive).
        snippet_chars: Maximum characters in each citation snippet.

    Returns:
        Citations numbered from 1 in input order, with duplicate chunk IDs
        collapsed.  Text is whitespace-normalised and truncated with an
        ellipsis when necessary.

    Raises:
        ValueError: If either bound is not positive.
    """
    if max_citations <= 0:
        raise ValueError("max_citations must be positive")
    if snippet_chars <= 0:
        raise ValueError("snippet_chars must be positive")

    citations: list[Citation] = []
    seen: set[uuid.UUID] = set()
    for item in evidence:
        chunk, score, sources = _coerce_evidence(item)
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        citations.append(
            Citation(
                index=len(citations) + 1,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                section_id=chunk.section_id,
                heading=chunk.heading,
                snippet=_snippet(chunk.chunk_text, snippet_chars),
                score=score,
                sources=sources,
                metadata=dict(chunk.metadata),
            )
        )
        if len(citations) >= max_citations:
            break
    return citations


def citations_as_dicts(citations: Sequence[Citation]) -> list[dict[str, Any]]:
    """Serialise citations for API payloads and persisted message metadata."""
    return [citation.to_dict() for citation in citations]


def _coerce_evidence(
    item: RetrievedChunk | RankedChunk,
) -> tuple[RetrievedChunk, float | None, tuple[str, ...]]:
    if isinstance(item, RankedChunk):
        return item.chunk, item.score, item.sources
    if isinstance(item, RetrievedChunk):
        return item, item.score, (item.source,)
    raise TypeError(
        "evidence must contain RetrievedChunk or RankedChunk objects, "
        f"got {type(item).__name__}"
    )


def _snippet(text: str, max_chars: int) -> str:
    normalized = _WHITESPACE_RE.sub(" ", text or "").strip()
    if len(normalized) <= max_chars:
        return normalized
    # Prefer a word boundary so snippets stay readable, but never lose more
    # than roughly a quarter of the configured budget to the search.
    cut = normalized.rfind(" ", 0, max_chars + 1)
    if cut < max_chars // 2:
        cut = max_chars
    return normalized[:cut].rstrip() + "…"


__all__ = [
    "DEFAULT_MAX_CITATIONS",
    "DEFAULT_SNIPPET_CHARS",
    "Citation",
    "build_citations",
    "citations_as_dicts",
]
