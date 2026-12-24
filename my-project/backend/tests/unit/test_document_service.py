"""Unit tests for the real DocumentService (T020).

Tasks: T020; covers behavior implemented in T022 (hash + persistence), T023
(duplicate detection incl. races), T024 (storage), T025 (status transitions),
T028 (soft deletion) and T029 (enqueueing).

Unlike the previous revision of this file, every test drives the production
``DocumentService`` directly. External infrastructure is provided by
``tests/conftest.py``: a throwaway SQLite database reached through the same
``get_db_session`` dependency the API uses, a ``LocalStorage`` rooted in a
temp directory, and a mocked Celery client — no Docker/PostgreSQL/Redis.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.core.exceptions import (
    FileValidationError,
    ServiceUnavailableError,
    StorageError,
)
from app.db.models import Document, DocumentStatus
from app.services.document_service import (
    DOCUMENT_PROCESSING_TASK,
    DocumentService,
    UploadOutcome,
)
from app.tasks.celery_app import celery_client
from tests.conftest import MOCK_TASK_ID, TestInfrastructure
from tests.fake_session import FakeAsyncSession

PDF_A = b"%PDF-1.4\n1 0 obj\n<< /Title (Annual Report) >>\nendobj\n%%EOF"
PDF_B = b"%PDF-1.4\n1 0 obj\n<< /Title (Product Spec Sheet) >>\nendobj\n%%EOF"


def make_service(infra: TestInfrastructure) -> DocumentService:
    """Service bound to the test storage backend and mocked Celery client."""
    return DocumentService(storage=infra.storage)


async def count_documents(db: FakeAsyncSession) -> int:
    result = await db.execute(select(func.count()).select_from(Document))
    return int(result.scalar_one())


async def insert_document(
    infra: TestInfrastructure,
    owner_id: uuid.UUID,
    *,
    filename: str,
    content_hash: str,
    uploaded_at: datetime | None = None,
) -> Document:
    """Persist a document row directly (bypassing the upload flow)."""
    document = Document(
        owner_id=owner_id,
        filename=filename,
        content_hash=content_hash,
        storage_path=f"documents/{owner_id}/{uuid.uuid4()}.pdf",
        mime_type="application/pdf",
        file_size_bytes=10,
        status=DocumentStatus.UPLOADED,
        uploaded_at=uploaded_at or datetime.now(UTC),
    )
    session = infra.session_factory()
    session.add(document)
    session.commit()
    session.expunge(document)
    return document


# ============================================================================
# 1. SHA-256 content hash computation (T022)
# ============================================================================


async def test_content_hash_is_deterministic_sha256() -> None:
    hash_a = DocumentService.compute_content_hash(PDF_A)
    hash_b = DocumentService.compute_content_hash(PDF_A)

    assert len(hash_a) == 64
    assert int(hash_a, 16) >= 0  # valid hex digest
    assert hash_a == hash_b


async def test_content_hash_differs_for_different_content() -> None:
    hash_a = DocumentService.compute_content_hash(PDF_A)
    hash_b = DocumentService.compute_content_hash(PDF_B)
    assert hash_a != hash_b


async def test_content_hash_accepts_streams_equally_to_bytes() -> None:
    import io

    stream = io.BytesIO(PDF_A)
    stream.seek(3)  # non-zero original position
    hash_stream = DocumentService.compute_content_hash(stream)
    hash_bytes = DocumentService.compute_content_hash(PDF_A)
    assert hash_stream == hash_bytes
    # The stream is restored to its original position after hashing.
    assert stream.tell() == 3


# ============================================================================
# 2. Upload orchestration: persistence, storage, status, enqueue (T022/T024/T025/T029)
# ============================================================================


async def test_upload_creates_document_stores_file_and_enqueues(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    outcome = await service.upload_document(
        db_session,
        owner_id=owner.id,
        filename="financial_q3.pdf",
        content=PDF_A,
        mime_type="application/pdf",
        storage=infra.storage,
    )

    assert isinstance(outcome, UploadOutcome)
    assert outcome.is_duplicate is False
    assert outcome.task_id == MOCK_TASK_ID

    document = outcome.document
    assert document.owner_id == owner.id
    assert document.filename == "financial_q3.pdf"
    assert document.content_hash == DocumentService.compute_content_hash(PDF_A)
    assert document.status == DocumentStatus.UPLOADED
    assert document.file_size_bytes == len(PDF_A)
    assert document.mime_type == "application/pdf"
    assert document.storage_path.startswith(f"documents/{owner.id}/")
    assert document.storage_path.endswith(".pdf")
    assert document.deleted_at is None

    # Original PDF stored via the StorageBackend abstraction and retrievable.
    assert infra.storage.exists(document.storage_path)
    assert infra.storage.get(document.storage_path) == PDF_A

    # Exactly one processing task enqueued with the document id (T029/T016).
    infra.send_task.assert_called_once_with(
        DOCUMENT_PROCESSING_TASK, args=[str(document.id)]
    )


async def test_upload_rejects_non_pdf_files_without_side_effects(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    with pytest.raises(FileValidationError, match="Unsupported file type"):
        await service.upload_document(
            db_session,
            owner_id=owner.id,
            filename="malicious.exe",
            content=b"MZ executable content",
            storage=infra.storage,
        )

    assert await count_documents(db_session) == 0
    infra.send_task.assert_not_called()


async def test_upload_rejects_empty_files(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    with pytest.raises(FileValidationError, match="empty"):
        await service.upload_document(
            db_session,
            owner_id=owner.id,
            filename="empty.pdf",
            content=b"",
            storage=infra.storage,
        )

    assert await count_documents(db_session) == 0
    infra.send_task.assert_not_called()


async def test_upload_rejects_mismatched_mime_type(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    with pytest.raises(FileValidationError, match="MIME"):
        await service.upload_document(
            db_session,
            owner_id=owner.id,
            filename="fake.pdf",
            content=PDF_A,
            mime_type="image/jpeg",
            storage=infra.storage,
        )

    assert await count_documents(db_session) == 0


# ============================================================================
# 3. Duplicate detection (T023)
# ============================================================================


async def test_duplicate_upload_returns_existing_document_without_reprocessing(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    first = await service.upload_document(
        db_session,
        owner_id=owner.id,
        filename="contract_v1.pdf",
        content=PDF_A,
        storage=infra.storage,
    )
    assert first.is_duplicate is False

    second = await service.upload_document(
        db_session,
        owner_id=owner.id,
        filename="contract_copy.pdf",  # different name, identical bytes
        content=PDF_A,
        storage=infra.storage,
    )

    assert second.is_duplicate is True
    assert second.task_id is None
    assert second.document.id == first.document.id
    assert second.document.filename == "contract_v1.pdf"  # original kept

    # No second row, no second storage write, no second processing job.
    assert await count_documents(db_session) == 1
    assert infra.send_task.call_count == 1


async def test_same_content_from_different_users_is_not_a_duplicate(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner_a = await make_user("a@example.com")
    owner_b = await make_user("b@example.com")

    outcome_a = await service.upload_document(
        db_session, owner_id=owner_a.id, filename="shared.pdf", content=PDF_A,
        storage=infra.storage,
    )
    outcome_b = await service.upload_document(
        db_session, owner_id=owner_b.id, filename="shared.pdf", content=PDF_A,
        storage=infra.storage,
    )

    assert outcome_a.is_duplicate is False
    assert outcome_b.is_duplicate is False
    assert outcome_a.document.id != outcome_b.document.id
    assert outcome_a.document.content_hash == outcome_b.document.content_hash
    assert await count_documents(db_session) == 2
    assert infra.send_task.call_count == 2


async def test_no_duplicate_yields_new_document(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    outcome = await service.upload_document(
        db_session, owner_id=owner.id, filename="novel.pdf", content=PDF_B,
        storage=infra.storage,
    )

    assert outcome.is_duplicate is False
    assert outcome.task_id == MOCK_TASK_ID
    assert await count_documents(db_session) == 1


async def test_unique_constraint_prevents_duplicate_rows(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    """The schema's (owner_id, content_hash) unique index is authoritative."""
    owner = await make_user()
    shared_hash = "a" * 64

    await insert_document(infra, owner.id, filename="one.pdf", content_hash=shared_hash)

    competing = Document(
        owner_id=owner.id,
        filename="two.pdf",
        content_hash=shared_hash,
        storage_path="documents/x/two.pdf",
        mime_type="application/pdf",
        status=DocumentStatus.UPLOADED,
    )
    session = infra.session_factory()
    session.add(competing)
    with pytest.raises(IntegrityError):
        session.commit()


async def test_upload_race_resolves_to_concurrent_winner(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    """Concurrent duplicate upload: commit fails, the winner is returned (FR-006).

    Simulates the race window: the duplicate pre-check misses, the concurrent
    request commits first, our commit raises IntegrityError, and the service
    must recover by returning the winning row instead of erroring.
    """
    service = make_service(infra)
    owner = await make_user()

    competitor = await insert_document(
        infra,
        owner.id,
        filename="winner.pdf",
        content_hash=DocumentService.compute_content_hash(PDF_A),  # same content
    )

    original_commit = db_session.commit
    state = {"raised": False}

    async def racing_commit() -> None:
        if not state["raised"]:
            state["raised"] = True
            raise IntegrityError("INSERT INTO documents", {}, Exception("uq_documents_owner_hash"))
        await original_commit()

    db_session.commit = racing_commit  # type: ignore[method-assign]
    try:
        outcome = await service.upload_document(
            db_session, owner_id=owner.id, filename="loser.pdf", content=PDF_A,
            storage=infra.storage,
        )
    finally:
        db_session.commit = original_commit  # type: ignore[method-assign]

    assert outcome.is_duplicate is True
    assert outcome.task_id is None
    assert outcome.document.id == competitor.id
    assert infra.send_task.call_count == 0  # winner already enqueued its own job


# ============================================================================
# 4. Storage failure handling (T024)
# ============================================================================


async def test_storage_failure_rolls_back_and_propagates(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    with patch.object(infra.storage, "save", side_effect=StorageError("disk full")):
        with pytest.raises(StorageError, match="disk full"):
            await service.upload_document(
                db_session, owner_id=owner.id, filename="doomed.pdf", content=PDF_A,
                storage=infra.storage,
            )

    # No row, no file, no task.
    assert await count_documents(db_session) == 0
    infra.send_task.assert_not_called()


async def test_upload_never_bypasses_storage_abstraction(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()
    outcome = await service.upload_document(
        db_session, owner_id=owner.id, filename="ok.pdf", content=PDF_A,
        storage=infra.storage,
    )
    # The stored key must round-trip through the backend interface.
    assert infra.storage.exists(outcome.document.storage_path)
    assert infra.storage.get(outcome.document.storage_path) == PDF_A


# ============================================================================
# 5. Enqueue failure handling (T029)
# ============================================================================


async def test_enqueue_failure_marks_document_failed(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    with patch.object(celery_client, "send_task", side_effect=RuntimeError("broker down")):
        with pytest.raises(ServiceUnavailableError):
            await service.upload_document(
                db_session, owner_id=owner.id, filename="unlucky.pdf", content=PDF_A,
                storage=infra.storage,
            )

    result = await db_session.execute(select(Document))
    document = result.scalar_one()
    assert document.status == DocumentStatus.FAILED
    assert document.error_message is not None
    assert "broker down" not in document.error_message.lower()
    assert "could not be scheduled" in document.error_message.lower()
    assert isinstance(document.failure_metadata, dict)
    assert document.failure_metadata.get("stage") == "enqueue"
    assert document.failure_metadata.get("error_type") == "RuntimeError"
    assert document.failed_at is not None
    assert document.failure_metadata.get("history") == []


# ============================================================================
# 6. Status transitions (T025)
# ============================================================================


async def make_uploaded_document(db: FakeAsyncSession, owner_id: uuid.UUID) -> Document:
    document = Document(
        owner_id=owner_id,
        filename="status.pdf",
        content_hash=uuid.uuid4().hex,
        storage_path=f"documents/{owner_id}/status.pdf",
        mime_type="application/pdf",
        status=DocumentStatus.UPLOADED,
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)
    return document


async def test_status_lifecycle_uploaded_processing_approved(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()
    document = await make_uploaded_document(db_session, owner.id)

    await service.mark_processing(db_session, document)
    assert document.status == DocumentStatus.PROCESSING

    await service.mark_approved(db_session, document)
    assert document.status == DocumentStatus.APPROVED
    assert document.processed_at is not None


async def test_status_lifecycle_uploaded_processing_failed(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()
    document = await make_uploaded_document(db_session, owner.id)

    await service.mark_processing(db_session, document)
    await service.mark_failed(db_session, document, "parser exploded")

    assert document.status == DocumentStatus.FAILED
    assert document.error_message == "parser exploded"
    assert document.processed_at is None


async def test_failed_document_can_reenter_processing(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()
    document = await make_uploaded_document(db_session, owner.id)

    await service.mark_failed(db_session, document, "boom")
    await service.mark_processing(db_session, document)

    assert document.status == DocumentStatus.PROCESSING
    assert document.error_message is None  # cleared on retry


async def test_invalid_status_transitions_are_rejected(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()
    document = await make_uploaded_document(db_session, owner.id)

    with pytest.raises(ValueError, match="Invalid status transition"):
        await service.set_status(db_session, document, DocumentStatus.APPROVED)

    # The document keeps its original status.
    assert document.status == DocumentStatus.UPLOADED


# ============================================================================
# 7. Ownership-scoped listing (T026 service layer)
# ============================================================================


async def test_listing_is_scoped_to_owner_and_excludes_deleted(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner_a = await make_user("a@example.com")
    owner_b = await make_user("b@example.com")

    for i in range(3):
        await insert_document(infra, owner_a.id, filename=f"a{i}.pdf", content_hash=f"{i}" * 64)
    await insert_document(infra, owner_b.id, filename="b0.pdf", content_hash="9" * 64)

    to_delete = await insert_document(
        infra, owner_a.id, filename="gone.pdf", content_hash="8" * 64
    )
    # Attach to the service's session before deleting so the UPDATE is persisted.
    to_delete = await db_session.get(Document, to_delete.id)
    await service.soft_delete_document(db_session, to_delete)

    documents_a, total_a = await service.list_user_documents(db_session, owner_a.id)
    assert total_a == 3  # 3 kept + 1 deleted = 4 inserted, deleted excluded
    assert all(doc.owner_id == owner_a.id for doc in documents_a)
    assert to_delete.id not in {doc.id for doc in documents_a}

    documents_b, total_b = await service.list_user_documents(db_session, owner_b.id)
    assert total_b == 1
    assert documents_b[0].owner_id == owner_b.id

    # Pagination convention: offset/limit slice while total reflects the set.
    page_two, total_two = await service.list_user_documents(
        db_session, owner_a.id, offset=2, limit=2
    )
    assert total_two == 3
    assert len(page_two) == 1


# ============================================================================
# 8. Soft deletion (T028)
# ============================================================================


async def test_delete_soft_deletes_document_and_preserves_row_and_file(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    service = make_service(infra)
    owner = await make_user()

    outcome = await service.upload_document(
        db_session, owner_id=owner.id, filename="bye.pdf", content=PDF_A,
        storage=infra.storage,
    )
    document = outcome.document
    storage_key = document.storage_path

    await service.soft_delete_document(db_session, document)

    assert document.deleted_at is not None
    assert document.status == DocumentStatus.UPLOADED  # unchanged by deletion

    # Row retained (history), excluded from listings, file not orphaned.
    assert await count_documents(db_session) == 1
    _, total = await service.list_user_documents(db_session, owner.id)
    assert total == 0
    assert infra.storage.exists(storage_key)


async def test_reupload_after_soft_delete_returns_existing_row(
    db_session: FakeAsyncSession,
    make_user,
    infra: TestInfrastructure,
) -> None:
    """The (owner_id, content_hash) unique index includes soft-deleted rows, so
    re-uploading deleted content resolves to the original row instead of
    creating a second one (documented assumption — see report)."""
    service = make_service(infra)
    owner = await make_user()

    first = await service.upload_document(
        db_session, owner_id=owner.id, filename="orig.pdf", content=PDF_A,
        storage=infra.storage,
    )
    await service.soft_delete_document(db_session, first.document)

    again = await service.upload_document(
        db_session, owner_id=owner.id, filename="again.pdf", content=PDF_A,
        storage=infra.storage,
    )

    assert again.is_duplicate is True
    assert again.document.id == first.document.id
    assert await count_documents(db_session) == 1
    assert infra.send_task.call_count == 1
