"""Shared factories for document API tests (T032–T034).

The database is a throwaway SQLite file supplied by ``tests/conftest.py``;
these helpers insert rows directly so list/detail/status/delete tests do not
depend on upload behaviour they are not exercising.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from httpx import AsyncClient

from app.db.models import Document, DocumentStatus
from tests.conftest import TestInfrastructure


def persist_document(
    infra: TestInfrastructure,
    owner_id: uuid.UUID,
    *,
    filename: str = "report.pdf",
    status: DocumentStatus = DocumentStatus.UPLOADED,
    uploaded_at: datetime | None = None,
    deleted_at: datetime | None = None,
    error_message: str | None = None,
    processed_at: datetime | None = None,
    content_hash: str | None = None,
    storage_path: str | None = None,
) -> Document:
    """Insert a document row and return a detached instance."""
    document = Document(
        owner_id=owner_id,
        filename=filename,
        content_hash=content_hash or uuid.uuid4().hex,
        storage_path=storage_path or f"documents/{owner_id}/{uuid.uuid4()}.pdf",
        mime_type="application/pdf",
        file_size_bytes=128,
        status=status,
        uploaded_at=uploaded_at or datetime.now(UTC),
        processed_at=processed_at,
        deleted_at=deleted_at,
        error_message=error_message,
    )
    session = infra.session_factory()
    try:
        session.add(document)
        session.commit()
        session.refresh(document)
        session.expunge(document)
    finally:
        session.close()
    return document


def reload_document(infra: TestInfrastructure, document_id: uuid.UUID) -> Document | None:
    """Read a document row back from the test database."""
    session = infra.session_factory()
    try:
        document = session.get(Document, document_id)
        if document is not None:
            session.expunge(document)
        return document
    finally:
        session.close()


def update_document(
    infra: TestInfrastructure,
    document_id: uuid.UUID,
    **values: Any,
) -> None:
    """Update arbitrary columns on a stored document."""
    session = infra.session_factory()
    try:
        document = session.get(Document, document_id)
        if document is None:
            raise AssertionError(f"Document {document_id} not found")
        for key, value in values.items():
            setattr(document, key, value)
        session.commit()
    finally:
        session.close()


async def upload_pdf(
    client: AsyncClient,
    headers: dict[str, str],
    *,
    filename: str = "report.pdf",
    content: bytes = b"%PDF-1.4\nMock document content\n%%EOF",
) -> Any:
    """Upload a small valid-looking PDF through the real API endpoint."""
    return await client.post(
        "/api/documents/upload",
        files={"file": (filename, content, "application/pdf")},
        headers=headers,
    )
