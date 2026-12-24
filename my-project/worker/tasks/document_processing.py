"""Document processing Celery task (T016, T042, T044).

Runs the full ingestion pipeline in the background worker:

    load document → mark PROCESSING → read stored PDF → parse (with OCR
    fallback) → normalise/chunk into parent sections + child chunks → build
    metadata → embed chunks → persist pages/sections/chunks/embeddings →
    mark APPROVED (or FAILED with an actionable error).

The Celery configuration (task name, ``bind=True``, retries) comes from T016
and is preserved.  ``process_document_async`` is the testable core; the Celery
task is a thin synchronous wrapper.

Failure handling (T044) guarantees a terminal state: any exception is caught,
the transaction is rolled back, and the document is moved to ``FAILED`` with
the error text.  A document is never left stuck in ``PROCESSING``.  Re-running
the task is safe because ``FAILED``/``PROCESSING`` documents can re-enter the
pipeline and existing rows are replaced (T041).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from celery import Task
from celery_worker import celery_app
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.core.metrics import observe_document_processing
from app.db.models import Document, DocumentStatus
from app.db.session import async_session_factory
from app.rag.chunker import ParentChildChunker
from app.rag.embedding_provider import EmbeddingProvider, get_embedding_provider
from app.rag.ocr import TesseractOCRProvider
from app.rag.parser import PDFParser
from app.rag.persistence import persist_chunking_result
from app.services.document_service import document_service
from app.storage import get_storage
from app.storage.interface import StorageBackend

logger = get_logger(__name__)

_MAX_ERROR_LENGTH = 1000


@celery_app.task(  # type: ignore[untyped-decorator]
    name="tasks.document_processing.process_document",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def process_document(
    self: Task,
    document_id: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Process an uploaded document in the background.

    Args:
        document_id: UUID identifier of the uploaded document.
        **kwargs: Test hooks (``db``, ``storage``, ``parser``,
            ``embedding_provider``, ``chunker``).  Production callers pass only
            ``document_id`` so Celery's JSON serializer stays happy.

    Returns:
        A JSON-serialisable outcome dict containing the final status.
    """
    task_id = self.request.id if getattr(self, "request", None) else None
    return asyncio.run(
        process_document_async(
            document_id,
            task_id=task_id,
            db=kwargs.get("db"),
            storage=kwargs.get("storage"),
            parser=kwargs.get("parser"),
            embedding_provider=kwargs.get("embedding_provider"),
            chunker=kwargs.get("chunker"),
        )
    )


async def process_document_async(
    document_id: str | uuid.UUID,
    *,
    task_id: str | None = None,
    db: AsyncSession | None = None,
    storage: StorageBackend | None = None,
    parser: PDFParser | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    chunker: ParentChildChunker | None = None,
) -> dict[str, Any]:
    """Execute the ingestion pipeline for one document.

    ``db`` and the other keyword arguments are injection points for tests.  In
    production they are omitted and real infrastructure is resolved lazily.
    """
    try:
        document_uuid = uuid.UUID(str(document_id))
    except (TypeError, ValueError):
        logger.error("document_processing_invalid_id", document_id=str(document_id))
        return {
            "status": DocumentStatus.FAILED.value,
            "document_id": str(document_id),
            "task_id": task_id,
            "error": f"Invalid document id: {document_id!r}",
        }

    if db is not None:
        return await _run_pipeline(
            db,
            document_uuid,
            task_id=task_id,
            storage=storage,
            parser=parser,
            embedding_provider=embedding_provider,
            chunker=chunker,
        )

    async with async_session_factory() as session:
        return await _run_pipeline(
            session,
            document_uuid,
            task_id=task_id,
            storage=storage,
            parser=parser,
            embedding_provider=embedding_provider,
            chunker=chunker,
        )


async def _run_pipeline(
    db: AsyncSession,
    document_uuid: uuid.UUID,
    *,
    task_id: str | None,
    storage: StorageBackend | None,
    parser: PDFParser | None,
    embedding_provider: EmbeddingProvider | None,
    chunker: ParentChildChunker | None,
) -> dict[str, Any]:
    doc_id = str(document_uuid)
    started = time.perf_counter()
    logger.info(
        "document_processing_task_started",
        task_id=task_id,
        document_id=doc_id,
    )

    document = await db.get(Document, document_uuid)
    if document is None:
        logger.warning("document_processing_not_found", document_id=doc_id)
        return {
            "status": "NOT_FOUND",
            "document_id": doc_id,
            "task_id": task_id,
            "error": "Document not found",
        }

    current = DocumentStatus(str(document.status))
    if current is DocumentStatus.APPROVED:
        logger.info("document_processing_already_approved", document_id=doc_id)
        return _result("APPROVED", doc_id, task_id, skipped=True)

    try:
        if current is not DocumentStatus.PROCESSING:
            # UPLOADED and FAILED are both valid entry points (retries).
            await document_service.mark_processing(db, document)
        document = await db.get(Document, document_uuid)
        if document is None:  # pragma: no cover - defensive
            raise RuntimeError("Document disappeared before processing")

        backend = storage if storage is not None else get_storage()
        parser_impl = parser or PDFParser(ocr_provider=TesseractOCRProvider())
        provider = embedding_provider or get_embedding_provider()
        chunker_impl = chunker or ParentChildChunker()

        raw_pdf = backend.get(document.storage_path)
        parsed = parser_impl.parse(raw_pdf, filename=document.filename)
        chunking = chunker_impl.chunk(
            parsed,
            document_id=document.id,
            filename=document.filename,
            document_type=_document_type(document),
            uploaded_at=document.uploaded_at,
        )

        if not chunking.chunks:
            raise ProcessingFailure(
                "No extractable text was found in the document. If it is a "
                "scanned PDF, ensure OCR is available."
            )

        vectors = provider.embed_documents([chunk.text for chunk in chunking.chunks])
        persisted = await persist_chunking_result(
            db,
            document=document,
            result=chunking,
            embeddings=vectors,
            embedding_model=provider.model_name,
            pages=parsed.pages,
            document_type=_document_type(document),
        )
        await db.commit()
        await document_service.mark_approved(db, document)

        logger.info(
            "document_processing_task_completed",
            task_id=task_id,
            document_id=doc_id,
            pages=len(persisted.pages),
            sections=len(persisted.sections),
            chunks=persisted.chunk_count,
            embedding_model=provider.model_name,
        )
        try:
            observe_document_processing("approved", time.perf_counter() - started)
        except Exception:
            pass
        return _result(
            "APPROVED",
            doc_id,
            task_id,
            pages=len(persisted.pages),
            sections=len(persisted.sections),
            chunks=persisted.chunk_count,
            embedding_model=provider.model_name,
        )
    except Exception as exc:  # noqa: BLE001 - terminal failure handling
        await _mark_failed(db, document_uuid, exc, task_id=task_id)
        try:
            observe_document_processing("failed", time.perf_counter() - started)
        except Exception:
            pass
        return {
            "status": DocumentStatus.FAILED.value,
            "document_id": doc_id,
            "task_id": task_id,
            "error": _format_error(exc),
        }


class ProcessingFailure(RuntimeError):
    """Clear, user-facing pipeline failure (e.g. no extractable text)."""


def _safe_error_message(message: str | None) -> str:
    text = " ".join(str(message or "").split()).strip()
    if not text:
        return "Document processing failed. Please retry."
    return text[:500]


def _failure_metadata(
    *,
    message: str,
    task_id: str | None,
    exc: Exception,
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    history: list[dict[str, Any]] = []
    if isinstance(previous, dict):
        prev_hist = previous.get("history")
        if isinstance(prev_hist, list):
            for item in prev_hist[-4:]:
                if isinstance(item, dict):
                    history.append({
                        "message": _safe_error_message(item.get("message")),
                        "stage": item.get("stage"),
                        "task_id": item.get("task_id"),
                        "error_type": item.get("error_type"),
                        "occurred_at": item.get("occurred_at"),
                    })
        if previous.get("message") or previous.get("error_type"):
            history.append({
                "message": _safe_error_message(previous.get("message")),
                "stage": previous.get("stage"),
                "task_id": previous.get("task_id"),
                "error_type": previous.get("error_type"),
                "occurred_at": previous.get("occurred_at"),
            })
    compact: list[dict[str, Any]] = []
    for item in history:
        if not compact or compact[-1] != item:
            compact.append(item)
    return {
        "message": _safe_error_message(message),
        "stage": "processing",
        "task_id": task_id,
        "error_type": type(exc).__name__,
        "occurred_at": now,
        "history": compact[-5:],
    }


async def _mark_failed(
    db: AsyncSession,
    document_uuid: uuid.UUID,
    exc: Exception,
    *,
    task_id: str | None,
) -> None:
    message = _safe_error_message(_format_error(exc))
    logger.error(
        "document_processing_failed",
        task_id=task_id,
        document_id=str(document_uuid),
        error_type=type(exc).__name__,
    )
    try:
        await db.rollback()
        document = await db.get(Document, document_uuid)
        if document is None:  # pragma: no cover - defensive
            return
        current = DocumentStatus(str(document.status))
        if current not in {
            DocumentStatus.UPLOADED,
            DocumentStatus.PROCESSING,
            DocumentStatus.FAILED,
        }:
            return
        previous = document.failure_metadata if isinstance(document.failure_metadata, dict) else None
        document.status = DocumentStatus.FAILED
        document.error_message = message
        document.processed_at = None
        document.failed_at = datetime.now(UTC)
        document.failure_metadata = _failure_metadata(
            message=message,
            task_id=task_id,
            exc=exc,
            previous=previous,
        )
        await db.commit()
    except Exception:  # noqa: BLE001 - terminal fallback
        await db.rollback()
        logger.exception(
            "document_processing_failure_persist_failed",
            task_id=task_id,
            document_id=str(document_uuid),
        )


def _format_error(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    text = f"{exc.__class__.__name__}: {message}"
    return text[:_MAX_ERROR_LENGTH]


def _document_type(document: Document) -> str:
    mime = (document.mime_type or "").lower()
    if mime == "application/pdf" or (document.filename or "").lower().endswith(".pdf"):
        return "pdf"
    return mime or "document"


def _result(
    status: str,
    document_id: str,
    task_id: str | None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "status": status,
        "document_id": document_id,
        "task_id": task_id,
        **extra,
    }


__all__ = ["process_document", "process_document_async", "ProcessingFailure"]
