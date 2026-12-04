"""Persistence of parsed pages, parent sections, child chunks and embeddings (T041).

The chunker and embedding provider produce plain dataclasses/vectors; this
module is the single place that turns them into ORM rows.  It reuses the
existing ``DocumentPage`` / ``DocumentSection`` / ``DocumentChunk`` models, so
the pgvector ``VECTOR(384)`` column, chunk metadata (FR-011), and section
relationships stay exactly as designed.

The helper only flushes; the caller (the worker, T042) owns the transaction and
decides when to commit.  Re-processing a document replaces its previous rows to
keep retries idempotent.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk, DocumentPage, DocumentSection
from app.rag.chunker import ChunkingResult
from app.rag.parser import ParsedPage


class PersistenceError(RuntimeError):
    """Raised when chunk/embedding output cannot be persisted safely."""


@dataclass(slots=True)
class PersistedChunks:
    """ORM rows written for one document."""

    pages: list[DocumentPage] = field(default_factory=list)
    sections: list[DocumentSection] = field(default_factory=list)
    chunks: list[DocumentChunk] = field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


async def persist_chunking_result(
    db: AsyncSession,
    *,
    document: Document,
    result: ChunkingResult,
    embeddings: Sequence[Sequence[float]],
    embedding_model: str,
    pages: Sequence[ParsedPage] | None = None,
    document_type: str = "pdf",
    replace_existing: bool = True,
) -> PersistedChunks:
    """Persist pages, parent sections, child chunks and their embeddings.

    Args:
        db: Active async session.
        document: Owning ``Document`` row (must already be flushed).
        result: Output of :class:`~app.rag.chunker.ParentChildChunker`.
        embeddings: One vector per chunk, in ``result.chunks`` order.
        embedding_model: Model identifier persisted with every vector.
        pages: Parsed pages to store for re-processing/diagnostics.
        document_type: Logical source type stored on each chunk.
        replace_existing: Delete previous pages/sections/chunks for the document
            first so retries do not duplicate rows.

    Raises:
        PersistenceError: If input sizes disagree or a chunk references an
            unknown parent section.
    """
    if not embedding_model:
        raise PersistenceError("embedding_model is required when persisting chunks")
    if len(embeddings) != len(result.chunks):
        raise PersistenceError(
            f"Received {len(embeddings)} embeddings for {len(result.chunks)} chunks"
        )

    if replace_existing:
        await _delete_existing(db, document.id)

    page_rows, page_by_number = await _persist_pages(db, document.id, pages or [])
    section_rows = await _persist_sections(db, document.id, result, page_by_number)
    chunk_rows = await _persist_chunks(
        db,
        document,
        result,
        embeddings,
        embedding_model=embedding_model,
        section_rows=section_rows,
        document_type=document_type,
    )
    return PersistedChunks(pages=page_rows, sections=section_rows, chunks=chunk_rows)


async def _delete_existing(db: AsyncSession, document_id: uuid.UUID) -> None:
    # Child rows first to satisfy foreign keys in PostgreSQL.
    await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
    await db.execute(
        delete(DocumentSection).where(DocumentSection.document_id == document_id)
    )
    await db.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
    await db.flush()


async def _persist_pages(
    db: AsyncSession,
    document_id: uuid.UUID,
    pages: Sequence[ParsedPage],
) -> tuple[list[DocumentPage], dict[int, DocumentPage]]:
    rows: list[DocumentPage] = []
    for page in pages:
        row = DocumentPage(
            document_id=document_id,
            page_number=page.page_number,
            page_text=page.text,
            is_ocr=page.is_ocr,
            page_metadata=dict(page.metadata),
        )
        db.add(row)
        rows.append(row)
    if rows:
        await db.flush()
    return rows, {row.page_number: row for row in rows}


async def _persist_sections(
    db: AsyncSession,
    document_id: uuid.UUID,
    result: ChunkingResult,
    page_by_number: dict[int, DocumentPage],
) -> list[DocumentSection]:
    rows: list[DocumentSection] = []
    for section in result.sections:
        page = page_by_number.get(section.page_number) if section.page_number else None
        row = DocumentSection(
            document_id=document_id,
            page_id=page.id if page is not None else None,
            page_number=section.page_number,
            heading=section.heading,
            section_text=section.text,
            start_offset=section.start_offset,
            end_offset=section.end_offset,
            section_order=section.section_order,
            section_metadata=dict(section.metadata),
        )
        db.add(row)
        rows.append(row)
    if rows:
        await db.flush()
    return rows


async def _persist_chunks(
    db: AsyncSession,
    document: Document,
    result: ChunkingResult,
    embeddings: Sequence[Sequence[float]],
    *,
    embedding_model: str,
    section_rows: Sequence[DocumentSection],
    document_type: str,
) -> list[DocumentChunk]:
    rows: list[DocumentChunk] = []
    for chunk, embedding in zip(result.chunks, embeddings, strict=True):
        if chunk.section_index is not None:
            if not 0 <= chunk.section_index < len(section_rows):
                raise PersistenceError(
                    f"Chunk references section index {chunk.section_index} but only "
                    f"{len(section_rows)} sections were persisted"
                )
        section = (
            section_rows[chunk.section_index] if chunk.section_index is not None else None
        )
        metadata: dict[str, Any] = dict(chunk.metadata)
        row = DocumentChunk(
            document_id=document.id,
            section_id=section.id if section is not None else None,
            chunk_text=chunk.text,
            chunk_order=chunk.chunk_order,
            page_number=chunk.page_number,
            heading=chunk.heading,
            filename=document.filename,
            document_type=document_type,
            chunk_metadata=metadata,
            embedding=[float(value) for value in embedding],
            embedding_model=embedding_model,
            token_count=chunk.token_count,
        )
        db.add(row)
        rows.append(row)
    if rows:
        await db.flush()
    return rows


__all__ = ["PersistedChunks", "PersistenceError", "persist_chunking_result"]
