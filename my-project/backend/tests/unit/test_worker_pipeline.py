"""Worker ingestion pipeline tests (T042/T044).

These tests run the real ``process_document_async`` pipeline end to end on a
throwaway SQLite database with in-memory PDFs, a fake embedding provider, and
``LocalStorage``.  PostgreSQL/pgvector, Redis and a running Celery worker are
*not* exercised; the stored embedding is parsed back by SQLAlchemy's Vector
type but similarity search is covered elsewhere.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from sqlalchemy import select

from app.db.models import (
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentSection,
    DocumentStatus,
)
from app.rag.embedding_provider import BaseEmbeddingProvider
from app.rag.parser import PDFParser
from tests.conftest import TestInfrastructure
from tests.helpers import persist_document, reload_document

_WORKER_ROOT = Path(__file__).resolve().parents[3] / "worker"
if str(_WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKER_ROOT))

from tasks.document_processing import process_document_async  # noqa: E402


class FakeEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic 384-dimension provider; never loads a model."""

    def __init__(self, *, batch_size: int = 4) -> None:
        super().__init__(
            model_name="test/fake-bge",
            dimension=384,
            batch_size=batch_size,
        )
        self.embedded: list[str] = []

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [[0.01] * self.dimension for _ in texts]


def _build_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Quarterly Report", fontsize=20)
    page.insert_text(
        (72, 110),
        "Revenue grew across all regions while operating costs remained stable.",
        fontsize=10,
    )
    page.insert_text((72, 150), "Risks", fontsize=14)
    page.insert_text(
        (72, 176),
        "Supply chain disruption and currency volatility remain key risks.",
        fontsize=10,
    )
    raw = document.tobytes()
    document.close()
    return raw


def _store_pdf(infra: TestInfrastructure, document: Document) -> None:
    infra.storage.save(document.storage_path, _build_pdf())


def _document_rows(
    infra: TestInfrastructure,
) -> tuple[list[DocumentPage], list[DocumentSection], list[DocumentChunk]]:
    session = infra.session_factory()
    try:
        pages = list(session.scalars(select(DocumentPage)).all())
        sections = list(session.scalars(select(DocumentSection)).all())
        chunks = list(session.scalars(select(DocumentChunk)).all())
        for row in [*pages, *sections, *chunks]:
            session.expunge(row)
        return pages, sections, chunks
    finally:
        session.close()


@pytest.mark.asyncio
async def test_pipeline_parses_chunks_embeds_and_persists(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    document = persist_document(infra, user.id, filename="report.pdf")
    _store_pdf(infra, document)
    provider = FakeEmbeddingProvider()

    result = await process_document_async(
        document.id,
        db=db_session,
        storage=infra.storage,
        parser=PDFParser(ocr_provider=None),
        embedding_provider=provider,
    )

    assert result["status"] == "APPROVED"
    assert result["chunks"] >= 1
    assert result["embedding_model"] == "test/fake-bge"

    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.APPROVED
    assert stored.processed_at is not None
    assert stored.error_message is None

    pages, sections, chunks = _document_rows(infra)
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert sections and sections[0].heading == "Quarterly Report"
    assert len(chunks) == result["chunks"]
    assert all(chunk.embedding is not None for chunk in chunks)
    assert all(len(chunk.embedding or []) == 384 for chunk in chunks)
    assert all(chunk.embedding_model == "test/fake-bge" for chunk in chunks)
    assert all(chunk.chunk_metadata for chunk in chunks)
    assert all(chunk.section_id is not None for chunk in chunks)
    assert all(chunk.filename == "report.pdf" for chunk in chunks)


@pytest.mark.asyncio
async def test_pipeline_marks_failed_on_parse_error(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    document = persist_document(infra, user.id)
    # Save a non-PDF payload so parsing fails deterministically.
    infra.storage.save(document.storage_path, b"not a pdf")

    result = await process_document_async(
        document.id,
        db=db_session,
        storage=infra.storage,
        parser=PDFParser(ocr_provider=None),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert result["status"] == "FAILED"
    assert "PDF" in result["error"]

    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.FAILED
    assert stored.error_message
    pages, sections, chunks = _document_rows(infra)
    assert pages == sections == chunks == []


@pytest.mark.asyncio
async def test_pipeline_marks_failed_when_embedding_fails(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    class ExplodingProvider(FakeEmbeddingProvider):
        def _embed_batch(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embedding backend offline")

    user = await make_user()
    document = persist_document(infra, user.id)
    _store_pdf(infra, document)

    result = await process_document_async(
        document.id,
        db=db_session,
        storage=infra.storage,
        parser=PDFParser(ocr_provider=None),
        embedding_provider=ExplodingProvider(),
    )

    assert result["status"] == "FAILED"
    assert "embedding backend offline" in result["error"]
    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.FAILED
    assert stored.error_message is not None
    assert "embedding backend offline" in stored.error_message
    assert "Traceback" not in stored.error_message
    assert isinstance(stored.failure_metadata, dict)
    assert stored.failure_metadata.get("stage") == "processing"
    assert stored.failure_metadata.get("error_type") == "RuntimeError"
    assert stored.failure_metadata.get("task_id") is None
    assert stored.failed_at is not None
    assert stored.failure_metadata.get("history") == []


@pytest.mark.asyncio
async def test_pipeline_marks_failed_when_pdf_has_no_text(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    blank = pymupdf.open()
    blank.new_page()
    raw = blank.tobytes()
    blank.close()

    user = await make_user()
    document = persist_document(infra, user.id)
    infra.storage.save(document.storage_path, raw)

    result = await process_document_async(
        document.id,
        db=db_session,
        storage=infra.storage,
        parser=PDFParser(ocr_provider=None),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert result["status"] == "FAILED"
    assert "No extractable text" in result["error"]
    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.FAILED


@pytest.mark.asyncio
async def test_pipeline_returns_not_found_for_unknown_document(
    infra: TestInfrastructure,
    db_session: Any,
) -> None:
    result = await process_document_async(
        uuid.uuid4(),
        db=db_session,
        storage=infra.storage,
        parser=PDFParser(ocr_provider=None),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert result["status"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_pipeline_rejects_invalid_document_id(db_session: Any) -> None:
    result = await process_document_async("not-a-uuid", db=db_session)

    assert result["status"] == "FAILED"
    assert "Invalid document id" in result["error"]


@pytest.mark.asyncio
async def test_pipeline_skips_already_approved_document(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    document = persist_document(
        infra,
        user.id,
        status=DocumentStatus.APPROVED,
    )

    result = await process_document_async(document.id, db=db_session)

    assert result["status"] == "APPROVED"
    assert result["skipped"] is True


@pytest.mark.asyncio
async def test_pipeline_reruns_failed_document_and_replaces_rows(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    document = persist_document(
        infra,
        user.id,
        status=DocumentStatus.FAILED,
        error_message="previous failure",
    )
    _store_pdf(infra, document)

    result = await process_document_async(
        document.id,
        db=db_session,
        storage=infra.storage,
        parser=PDFParser(ocr_provider=None),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert result["status"] == "APPROVED"
    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.APPROVED
    assert stored.error_message is None
    _pages, _sections, chunks = _document_rows(infra)
    assert len(chunks) == result["chunks"], "re-run must not duplicate chunks"
