"""Document service — upload orchestration, persistence, duplicates, status, deletion.

Tasks: T016, T022, T023, T024, T025, T028, T029.
Spec: FR-002 – FR-006, FR-023 – FR-024, FR-028; plan.md §5 (ingestion pipeline).

The service owns all document business logic; routers stay thin (plan.md §4
"Keep controllers thin and business logic in services"). Database access uses
the async SQLAlchemy session provided by ``app.db.session.get_db_session`` and
file I/O goes exclusively through a :class:`~app.storage.interface.StorageBackend`
passed in by the caller — the service never touches the filesystem directly.

Upload flow (plan.md §5, spec FR-002 – FR-006):

1. Validate filename / MIME type / size  (``validate_file_upload``, T013).
2. Compute the SHA-256 content hash.
3. Look for a same-user duplicate by ``(owner_id, content_hash)``; if one
   exists, return it immediately — no second row, no storage write, no
   re-enqueue (FR-006, spec edge case).
4. Create the ``Document`` row with status ``UPLOADED``.
5. Store the original PDF via the storage backend.
6. Commit; on a concurrent-duplicate constraint violation (unique index
   ``uq_documents_owner_hash``) resolve to the winning row instead of raising.
7. Enqueue ``tasks.document_processing.process_document`` (T029) and return
   the task id.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, BinaryIO

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.models import Document, DocumentStatus

if TYPE_CHECKING:
    # Runtime import is lazy (see ``DocumentService.storage``): ``app.storage``
    # transitively imports core.exceptions, which imports services.auth_service,
    # so a module-level import here would cycle via services/__init__.
    from app.storage.interface import StorageBackend

logger = get_logger(__name__)

# Constant for the document processing task name across backend and worker (T016)
DOCUMENT_PROCESSING_TASK = "tasks.document_processing.process_document"


def _safe_failure_message(message: str | None, *, fallback: str = "Document processing failed") -> str:
    text = " ".join(str(message or "").split()).strip()
    if not text:
        return fallback
    # Keep messages actionable but bounded; never propagate stack traces/blobs.
    return text[:500]


def _build_failure_metadata(
    *,
    message: str,
    stage: str | None = None,
    task_id: str | None = None,
    error_type: str | None = None,
    previous: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    history: list[dict[str, Any]] = []
    if isinstance(previous, dict):
        prior_history = previous.get("history")
        if isinstance(prior_history, list):
            for item in prior_history[-4:]:
                if isinstance(item, dict):
                    history.append({
                        "message": _safe_failure_message(item.get("message")),
                        "stage": item.get("stage"),
                        "task_id": item.get("task_id"),
                        "error_type": item.get("error_type"),
                        "occurred_at": item.get("occurred_at"),
                    })
        # preserve the last failure as a history entry when retrying/failing again
        if previous.get("message") or previous.get("error_type"):
            history.append({
                "message": _safe_failure_message(previous.get("message")),
                "stage": previous.get("stage"),
                "task_id": previous.get("task_id"),
                "error_type": previous.get("error_type"),
                "occurred_at": previous.get("occurred_at"),
            })
    # dedupe consecutive identical entries
    compact: list[dict[str, Any]] = []
    for item in history:
        if not compact or compact[-1] != item:
            compact.append(item)
    payload: dict[str, Any] = {
        "message": _safe_failure_message(message),
        "stage": stage,
        "task_id": task_id,
        "error_type": error_type,
        "occurred_at": now,
        "history": compact[-5:],
    }
    if extra:
        for key, value in extra.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                payload[key] = value
    return payload

# Allowed status transitions (T025, spec FR-005, plan.md §9).
# Lifecycle: UPLOADED → PROCESSING → APPROVED | FAILED; FAILED → PROCESSING
# is reserved for the retry path (implemented with T061).
_ALLOWED_TRANSITIONS: dict[DocumentStatus, set[DocumentStatus]] = {
    DocumentStatus.UPLOADED: {DocumentStatus.PROCESSING, DocumentStatus.FAILED},
    DocumentStatus.PROCESSING: {DocumentStatus.APPROVED, DocumentStatus.FAILED},
    DocumentStatus.FAILED: {DocumentStatus.PROCESSING},
}


@dataclass(frozen=True)
class UploadOutcome:
    """Result of an upload attempt.

    Attributes:
        document: The persisted document (existing row when ``is_duplicate``).
        is_duplicate: True when an existing same-user document was returned.
        task_id: Celery task id for a newly ingested document; ``None`` for
            duplicates (which are never re-enqueued, FR-006).
    """

    document: Document
    is_duplicate: bool
    task_id: str | None


class DocumentService:
    """Service handling document business logic and worker task invocation."""

    def __init__(self, storage: StorageBackend | None = None) -> None:
        """Optionally bind a storage backend; callers pass one explicitly.

        Args:
            storage: Storage backend for original files. When ``None`` the
                default backend is resolved lazily on first use, so unit tests
                can inject their own instance.
        """
        self._storage = storage

    # ------------------------------------------------------------------ #
    # Storage resolution                                                  #
    # ------------------------------------------------------------------ #

    @property
    def storage(self) -> StorageBackend:
        """Resolve the storage backend on first use (kept injectable for tests)."""
        if self._storage is None:
            from app.storage import get_storage  # local import avoids import cycles

            self._storage = get_storage()
        return self._storage

    @storage.setter
    def storage(self, backend: StorageBackend) -> None:
        self._storage = backend

    # ------------------------------------------------------------------ #
    # Content hashing (T022, FR-003)                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def compute_content_hash(content: bytes | bytearray | BinaryIO) -> str:
        """Compute the deterministic SHA-256 hex digest of document content.

        Accepts raw bytes or a readable binary stream; streams are consumed in
        chunks and rewound to their original position so callers keep a usable
        handle (FR-003).
        """
        hasher = hashlib.sha256()
        if isinstance(content, (bytes, bytearray, memoryview)):
            hasher.update(bytes(content))
            return hasher.hexdigest()

        if not hasattr(content, "read"):
            raise TypeError(
                f"Unsupported content type for hashing: {type(content).__name__}"
            )

        chunk_size = 64 * 1024
        original_position = content.tell() if hasattr(content, "tell") else 0
        if hasattr(content, "seek"):
            content.seek(0)
        while True:
            chunk = content.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
        if hasattr(content, "seek"):
            content.seek(original_position)
        return hasher.hexdigest()

    # ------------------------------------------------------------------ #
    # Duplicate detection (T023, FR-003 / FR-006)                         #
    # ------------------------------------------------------------------ #

    async def find_duplicate(
        self,
        db: AsyncSession,
        owner_id: uuid.UUID,
        content_hash: str,
    ) -> Document | None:
        """Return the owner's existing document with this content hash, if any.

        Duplicates are scoped per user (unique constraint ``uq_documents_owner_hash``);
        identical content uploaded by different users is a distinct document
        (FR-029). Includes soft-deleted rows: the unique index still holds them,
        so re-uploading such content surfaces as a conflict in :meth:`upload_document`.
        """
        result = await db.execute(
            select(Document).where(
                Document.owner_id == owner_id,
                Document.content_hash == content_hash,
            )
        )
        return result.scalar_one_or_none()

    # ------------------------------------------------------------------ #
    # Upload orchestration (T022, T023, T024, T029)                       #
    # ------------------------------------------------------------------ #

    async def upload_document(
        self,
        db: AsyncSession,
        *,
        owner_id: uuid.UUID,
        filename: str,
        content: bytes | bytearray,
        mime_type: str | None = None,
        storage: StorageBackend | None = None,
    ) -> UploadOutcome:
        """Validate, persist, store, and enqueue a document upload.

        Args:
            db: Async database session (caller-provided, not committed blindly —
                the service commits at the points noted below).
            owner_id: Authenticated user UUID who will own the document.
            filename: Original filename as uploaded.
            content: Raw PDF bytes.
            mime_type: Client-provided MIME type, validated when present.
            storage: Storage backend override; defaults to the configured one.

        Returns:
            :class:`UploadOutcome` with the document, duplicate flag, and task id.

        Raises:
            FileValidationError: Invalid filename, non-PDF type, or empty content.
            StorageError: The original file could not be stored (row rolled back).
            ConflictError: Same-user duplicate created concurrently.
            ServiceUnavailableError: The processing task could not be enqueued
                (document persisted but marked ``FAILED`` with the reason).
        """
        backend = storage if storage is not None else self.storage
        content = bytes(content)
        file_size = len(content)

        # Imported lazily: core.exceptions imports services.auth_service at module
        # level, so a module-level import here would form a cycle via services/__init__.
        # 1. Validation (T013 infrastructure reused — no duplicated logic).
        #    Same lazy-import rationale as above (core.dependencies ↔ api.dependencies).
        from app.core.dependencies import validate_file_upload
        from app.core.exceptions import ConflictError, ServiceUnavailableError, StorageError

        validate_file_upload(
            filename=filename,
            content_type=mime_type,
            file_size_bytes=file_size,
        )

        # 2. Content hash (FR-003).
        content_hash = self.compute_content_hash(content)

        # 3. Duplicate check scoped to this user (FR-006).
        duplicate = await self.find_duplicate(db, owner_id, content_hash)
        if duplicate is not None:
            logger.info(
                "document_upload_duplicate",
                owner_id=str(owner_id),
                document_id=str(duplicate.id),
                content_hash=content_hash,
            )
            return UploadOutcome(document=duplicate, is_duplicate=True, task_id=None)

        # 4. Create the document row (status UPLOADED, FR-005) — flush to obtain
        #    the generated id without committing.
        document = Document(
            owner_id=owner_id,
            filename=filename,
            content_hash=content_hash,
            storage_path="",  # set below once the key is known
            mime_type=mime_type or "application/pdf",
            file_size_bytes=file_size,
            status=DocumentStatus.UPLOADED,
            uploaded_at=datetime.now(UTC),
        )
        db.add(document)
        await db.flush()

        # 5. Store the original PDF through the abstraction (FR-002, T024).
        #    Safe deterministic key: documents/<owner>/<document>.pdf
        storage_key = f"documents/{owner_id}/{document.id}.pdf"
        try:
            relative_key = backend.save(storage_key, content)
        except StorageError:
            await db.rollback()
            logger.error(
                "document_upload_storage_failed",
                owner_id=str(owner_id),
                filename=filename,
                storage_key=storage_key,
            )
            raise
        document.storage_path = relative_key

        # 6. Commit; a concurrent upload of identical content is resolved to the
        #    winning row instead of surfacing an integrity error (FR-006, spec
        #    edge case "Concurrent uploads ... must not create duplicate jobs").
        try:
            await db.commit()
        except IntegrityError as exc:
            await db.rollback()
            winner = await self.find_duplicate(db, owner_id, content_hash)
            if winner is not None:
                logger.info(
                    "document_upload_duplicate_resolved_after_race",
                    owner_id=str(owner_id),
                    document_id=str(winner.id),
                )
                return UploadOutcome(
                    document=winner, is_duplicate=True, task_id=None
                )
            raise ConflictError(
                "Document could not be stored due to a conflicting upload"
            ) from exc

        await db.refresh(document)

        # 7. Enqueue background processing (T029) — only for new documents.
        try:
            task_id = self.enqueue_document_processing(document.id)
        except Exception as exc:
            safe_message = "Document was stored but processing could not be scheduled. Please retry later."
            await self.mark_failed(
                db,
                document,
                safe_message,
                stage="enqueue",
                error_type=type(exc).__name__,
            )
            logger.error(
                "document_processing_enqueue_failed",
                document_id=str(document.id),
                error_type=type(exc).__name__,
            )
            raise ServiceUnavailableError(safe_message) from exc

        logger.info(
            "document_uploaded",
            document_id=str(document.id),
            owner_id=str(owner_id),
            filename=filename,
            task_id=task_id,
        )
        return UploadOutcome(document=document, is_duplicate=False, task_id=task_id)

    # ------------------------------------------------------------------ #
    # Listing (T026)                                                      #
    # ------------------------------------------------------------------ #

    async def list_user_documents(
        self,
        db: AsyncSession,
        owner_id: uuid.UUID,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[Document], int]:
        """Return the owner's active documents and the total matching count.

        Soft-deleted documents are excluded (spec: deleted documents are removed
        from user-facing listings). Ordered newest first.
        """
        total_result = await db.execute(
            select(func.count())
            .select_from(Document)
            .where(Document.owner_id == owner_id, Document.deleted_at.is_(None))
        )
        total = int(total_result.scalar_one())

        result = await db.execute(
            select(Document)
            .where(Document.owner_id == owner_id, Document.deleted_at.is_(None))
            .order_by(Document.uploaded_at.desc())
            .offset(offset)
            .limit(limit)
        )
        documents = list(result.scalars().all())
        return documents, total

    # ------------------------------------------------------------------ #
    # Status transitions (T025, FR-005)                                   #
    # ------------------------------------------------------------------ #

    async def set_status(
        self,
        db: AsyncSession,
        document: Document,
        new_status: DocumentStatus,
        *,
        error_message: str | None = None,
        failure_stage: str | None = None,
        failure_task_id: str | None = None,
        failure_error_type: str | None = None,
        failure_extra: dict[str, Any] | None = None,
    ) -> Document:
        """Transition a document to ``new_status`` and persist it.

        Raises:
            ValueError: If the transition is not allowed by the lifecycle map.
        """
        current_status = DocumentStatus(str(document.status))
        if new_status not in _ALLOWED_TRANSITIONS.get(current_status, set()):
            raise ValueError(
                f"Invalid status transition: {current_status.value} → {new_status.value}"
            )

        document.status = new_status
        if new_status is DocumentStatus.APPROVED:
            document.processed_at = datetime.now(UTC)
            document.failed_at = None
            document.error_message = None
            # Keep failure history for audit/debugging; do not expose via API.
        if new_status is DocumentStatus.FAILED:
            safe_message = _safe_failure_message(error_message)
            document.error_message = safe_message
            document.failed_at = datetime.now(UTC)
            document.failure_metadata = _build_failure_metadata(
                message=safe_message,
                stage=failure_stage,
                task_id=failure_task_id,
                error_type=failure_error_type,
                previous=document.failure_metadata if isinstance(document.failure_metadata, dict) else None,
                extra=failure_extra,
            )
        if new_status is DocumentStatus.PROCESSING:
            # Preserve prior failure metadata/history for retries; clear active error.
            document.error_message = None
            document.processed_at = None
            if isinstance(document.failure_metadata, dict):
                document.failure_metadata = {
                    **document.failure_metadata,
                    "last_retry_requested_at": datetime.now(UTC).isoformat(),
                    "status": "retrying",
                }

        await db.commit()
        await db.refresh(document)
        logger.info(
            "document_status_changed",
            document_id=str(document.id),
            from_status=current_status.value,
            to_status=new_status.value,
        )
        return document

    async def mark_processing(self, db: AsyncSession, document: Document) -> Document:
        """Mark a document as being processed by the worker (UPLOADED/FAILED → PROCESSING)."""
        return await self.set_status(db, document, DocumentStatus.PROCESSING)

    async def mark_approved(self, db: AsyncSession, document: Document) -> Document:
        """Mark a document as successfully processed (PROCESSING → APPROVED)."""
        return await self.set_status(db, document, DocumentStatus.APPROVED)

    async def mark_failed(
        self,
        db: AsyncSession,
        document: Document,
        error_message: str,
        *,
        stage: str | None = None,
        task_id: str | None = None,
        error_type: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Document:
        """Mark a document as failed with a safe, user-facing reason."""
        return await self.set_status(
            db,
            document,
            DocumentStatus.FAILED,
            error_message=error_message,
            failure_stage=stage,
            failure_task_id=task_id,
            failure_error_type=error_type,
            failure_extra=extra,
        )

    # ------------------------------------------------------------------ #
    # Deletion (T028, FR-023 / FR-024)                                    #
    # ------------------------------------------------------------------ #

    async def soft_delete_document(self, db: AsyncSession, document: Document) -> None:
        """Soft-delete a document so it leaves listings and future retrieval.

        The row is retained (deleted_at set) to preserve conversation/citation
        history (models.py soft-delete design); the original file stays on
        storage and remains referenced by the row, so no orphaned files are
        produced. Retrieval stores are updated by the worker (Phase 4+).
        """
        document.deleted_at = datetime.now(UTC)
        await db.commit()
        logger.info(
            "document_soft_deleted",
            document_id=str(document.id),
            owner_id=str(document.owner_id),
        )

    # ------------------------------------------------------------------ #
    # Retry failed processing (T061)                                      #
    # ------------------------------------------------------------------ #

    async def retry_document(
        self,
        db: AsyncSession,
        document: Document,
    ) -> UploadOutcome:
        """Requeue a failed document for processing.

        Only FAILED, non-deleted documents owned by the caller may be retried.
        The document is moved to PROCESSING before dispatch so status is
        consistent even if the worker starts immediately.
        """
        from app.core.exceptions import (
            BadRequestError,
            ResourceNotFoundError,
            ServiceUnavailableError,
        )

        # ``get_owned_document`` normally filters deleted rows, but the service
        # defends itself too so direct callers cannot retry a soft-deleted row.
        if document.deleted_at is not None:
            raise ResourceNotFoundError(
                resource_type="Document", resource_id=str(document.id)
            )
        if DocumentStatus(str(document.status)) is not DocumentStatus.FAILED:
            raise BadRequestError("Only failed documents can be retried")

        await self.mark_processing(db, document)
        try:
            task_id = self.enqueue_document_processing(document.id)
        except Exception as exc:
            # The stored message is user-facing; keep the underlying exception
            # out of it and record only its type in logs so no broker/credential
            # detail can leak to clients.
            await self.mark_failed(
                db,
                document,
                "Failed to enqueue processing retry. Please try again later.",
            )
            logger.error(
                "document_processing_retry_enqueue_failed",
                document_id=str(document.id),
                error_type=type(exc).__name__,
            )
            raise ServiceUnavailableError(
                "Document retry could not be scheduled; please try again later"
            ) from exc

        logger.info(
            "document_processing_retry_enqueued",
            document_id=str(document.id),
            task_id=task_id,
        )
        return UploadOutcome(document=document, is_duplicate=False, task_id=task_id)

    # ------------------------------------------------------------------ #
    # Background task dispatch (T029, T016 client)                        #
    # ------------------------------------------------------------------ #

    def enqueue_document_processing(
        self,
        document_id: str | uuid.UUID,
        **task_kwargs: Any,
    ) -> str:
        """Enqueue an asynchronous document processing task to the worker.

        Dispatches the ``tasks.document_processing.process_document`` Celery task
        using the backend Celery client without importing worker runtime modules.

        Args:
            document_id: Unique UUID or UUID string of the uploaded document.
            **task_kwargs: Optional keyword arguments to pass to the task.

        Returns:
            The Celery task ID (str) assigned to the dispatched background job.
        """
        doc_id_str = str(document_id)
        logger.info(
            "dispatching_document_processing_task",
            document_id=doc_id_str,
            task_name=DOCUMENT_PROCESSING_TASK,
        )

        async_result = (
            celery_send(DOCUMENT_PROCESSING_TASK, args=[doc_id_str], kwargs=task_kwargs)
            if task_kwargs
            else celery_send(DOCUMENT_PROCESSING_TASK, args=[doc_id_str])
        )

        logger.info(
            "document_processing_task_dispatched",
            document_id=doc_id_str,
            task_id=async_result.id,
        )

        return str(async_result.id)


# Module-level indirection keeps ``celery_client.send_task`` patchable per call
# while preserving the exact call signature T019 asserts on.
def celery_send(*args: Any, **kwargs: Any) -> Any:
    from app.tasks.celery_app import celery_client  # local import avoids cycles

    return celery_client.send_task(*args, **kwargs)


# Stateless singleton instance safe for dependency injection and service calls
document_service = DocumentService()


def enqueue_document_processing(
    document_id: str | uuid.UUID,
    **task_kwargs: Any,
) -> str:
    """Module-level convenience wrapper for enqueueing document processing."""
    return document_service.enqueue_document_processing(document_id, **task_kwargs)
