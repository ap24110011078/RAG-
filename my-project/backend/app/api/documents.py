"""Document endpoints: upload, list, detail, status, and deletion.

Tasks: T021, T026, T027, T028.
Spec: FR-002 – FR-006, FR-023 – FR-024, FR-028, FR-029; plan.md §4.

All endpoints require authentication; ownership on id-addressed resources is
enforced with the T018 authorization dependency (``get_owned_document``), so
deleted documents are indistinguishable from missing ones (404) and other
users' documents yield 403. Business logic lives in
``app.services.document_service`` — routers stay thin (plan.md §4).
"""

# NOTE: ``from __future__ import annotations`` is deliberately absent —
# stringified (PEP 563) nested ``Annotated[PaginationParams, Depends(...)]``
# annotations are not resolvable by this FastAPI version's OpenAPI schema
# builder. Python 3.11+ natively supports the ``X | None`` unions used below.

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Response, UploadFile, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import (
    PaginationParams,
    get_current_active_user,
    get_owned_document,
    get_pagination,
)
from app.core.exceptions import ConflictError
from app.db.models import Document, DocumentStatus, User
from app.db.session import get_db_session
from app.services.document_service import document_service
from app.storage import get_storage
from app.storage.interface import StorageBackend

router = APIRouter(prefix="/documents", tags=["documents"])


# ===========================================================================
# Response schemas (Pydantic v2)
# ===========================================================================


class DocumentResponse(BaseModel):
    """Document metadata as exposed by list/detail endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_hash: str
    status: DocumentStatus
    mime_type: str
    file_size_bytes: int | None = None
    uploaded_at: datetime
    processed_at: datetime | None = None
    error_message: str | None = None


class DocumentUploadResponse(DocumentResponse):
    """Immediate upload acknowledgment (FR-004)."""

    is_duplicate: bool = False
    task_id: str | None = None


class DocumentListResponse(BaseModel):
    """Paginated collection of the authenticated user's documents."""

    items: list[DocumentResponse]
    total: int
    page: int
    page_size: int


class DocumentStatusResponse(BaseModel):
    """Current processing status of a document (FR-005)."""

    id: uuid.UUID
    status: DocumentStatus
    error_message: str | None = None
    processed_at: datetime | None = None


class DocumentRetryResponse(DocumentResponse):
    """Retry acknowledgement for a failed document."""

    task_id: str | None = None


# ===========================================================================
# Endpoints
# ===========================================================================


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF document",
)
async def upload_document(
    file: UploadFile,
    response: Response,
    current_user: Annotated[User, Depends(get_current_active_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    storage: Annotated[StorageBackend, Depends(get_storage)],
) -> DocumentUploadResponse:
    """Accept a PDF upload and acknowledge immediately (FR-002, FR-004).

    Returns 201 with the new document for first-time content, or 200 with the
    existing document and ``is_duplicate=true`` when the same user re-uploads
    identical content (FR-006). Validation, hashing, duplicate detection,
    storage, and enqueueing are delegated to ``document_service``.
    """
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        from app.core.exceptions import FileValidationError
        raise FileValidationError("File exceeds maximum allowed size of 25 MB")
    try:
        outcome = await document_service.upload_document(
            db,
            owner_id=current_user.id,
            filename=file.filename or "",
            content=content,
            mime_type=file.content_type,
            storage=storage,
        )
    except ConflictError:
        raise
    if outcome.is_duplicate:
        response.status_code = status.HTTP_200_OK

    payload = DocumentUploadResponse.model_validate(outcome.document)
    payload.is_duplicate = outcome.is_duplicate
    payload.task_id = outcome.task_id
    return payload


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List the authenticated user's documents",
)
async def list_documents(
    current_user: Annotated[User, Depends(get_current_active_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    pagination: Annotated[PaginationParams, Depends(get_pagination)],
) -> DocumentListResponse:
    """Return the caller's active documents, newest first, paginated.

    Soft-deleted documents are excluded; other users' documents are never
    visible (FR-029).
    """
    documents, total = await document_service.list_user_documents(
        db,
        current_user.id,
        offset=pagination.offset,
        limit=pagination.limit,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(doc) for doc in documents],
        total=total,
        page=pagination.page,
        page_size=pagination.page_size,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document details",
)
async def get_document(
    document: Annotated[Document, Depends(get_owned_document)],
) -> DocumentResponse:
    """Return metadata for one of the caller's documents.

    Ownership and soft-delete semantics are enforced by ``get_owned_document``:
    another user's document yields 403, deleted or missing documents 404.
    """
    return DocumentResponse.model_validate(document)


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get document processing status",
)
async def get_document_status(
    document: Annotated[Document, Depends(get_owned_document)],
) -> DocumentStatusResponse:
    """Return the current processing status of one of the caller's documents (FR-005)."""
    return DocumentStatusResponse(
        id=document.id,
        status=DocumentStatus(str(document.status)),
        error_message=document.error_message,
        processed_at=document.processed_at,
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
)
async def delete_document(
    document: Annotated[Document, Depends(get_owned_document)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> None:
    """Soft-delete one of the caller's documents (FR-023, FR-024).

    The document leaves user-facing listings and is excluded from future
    retrieval; the row is retained for citation/history integrity. Only the
    owner can delete; foreign documents yield 403, missing/deleted 404.
    """
    await document_service.soft_delete_document(db, document)


@router.post(
    "/{document_id}/retry",
    response_model=DocumentRetryResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retry a failed document",
)
async def retry_document(
    document: Annotated[Document, Depends(get_owned_document)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentRetryResponse:
    """Requeue a failed document for processing (owner-only)."""
    outcome = await document_service.retry_document(db, document)
    payload = DocumentRetryResponse.model_validate(outcome.document)
    payload.task_id = outcome.task_id
    return payload
