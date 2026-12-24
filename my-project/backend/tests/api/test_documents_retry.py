"""Focused API tests for the failed-document retry endpoint (T061).

The tests exercise the real FastAPI route and service with the SQLite database,
LocalStorage and mocked Celery client from ``tests/conftest.py``. No Redis or
worker process is involved.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from httpx import AsyncClient

from app.db.models import DocumentStatus
from app.services.document_service import DOCUMENT_PROCESSING_TASK, document_service
from tests.conftest import MOCK_TASK_ID
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.helpers import persist_document, reload_document, update_document


@pytest.mark.asyncio
async def test_retry_success_requeues_failed_document(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(
        infra,
        owner.id,
        filename="failed.pdf",
        status=DocumentStatus.FAILED,
        error_message="parser exploded",
    )

    response = await client.post(
        f"/api/documents/{document.id}/retry", headers=auth_headers(owner)
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["id"] == str(document.id)
    assert payload["status"] == DocumentStatus.PROCESSING.value
    assert payload["task_id"] == MOCK_TASK_ID
    assert payload["error_message"] is None

    stored = reload_document(infra, document.id)
    assert DocumentStatus(str(stored.status)) is DocumentStatus.PROCESSING
    assert stored.error_message is None
    infra.send_task.assert_called_once_with(
        DOCUMENT_PROCESSING_TASK, args=[str(document.id)]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [DocumentStatus.UPLOADED, DocumentStatus.PROCESSING, DocumentStatus.APPROVED],
)
async def test_retry_rejects_non_failed_documents(
    status: DocumentStatus,
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(infra, owner.id, status=status)

    response = await client.post(
        f"/api/documents/{document.id}/retry", headers=auth_headers(owner)
    )

    assert response.status_code == 400
    assert DocumentStatus(str(reload_document(infra, document.id).status)) is status
    infra.send_task.assert_not_called()


@pytest.mark.asyncio
async def test_retry_is_owner_only(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user(email="owner@example.com")
    other = await make_user(email="other@example.com")
    document = persist_document(infra, owner.id, status=DocumentStatus.FAILED)

    response = await client.post(
        f"/api/documents/{document.id}/retry", headers=auth_headers(other)
    )

    assert response.status_code == 403
    assert (
        DocumentStatus(str(reload_document(infra, document.id).status))
        is DocumentStatus.FAILED
    )
    infra.send_task.assert_not_called()


@pytest.mark.asyncio
async def test_retry_missing_and_deleted_documents_are_404(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    deleted = persist_document(infra, owner.id, status=DocumentStatus.FAILED)

    # Delete through the real endpoint so deleted_at is set by the service.
    assert (
        await client.delete(f"/api/documents/{deleted.id}", headers=auth_headers(owner))
    ).status_code == 204

    headers = auth_headers(owner)
    assert (
        await client.post(f"/api/documents/{uuid.uuid4()}/retry", headers=headers)
    ).status_code == 404
    assert (
        await client.post(f"/api/documents/{deleted.id}/retry", headers=headers)
    ).status_code == 404
    infra.send_task.assert_not_called()


@pytest.mark.asyncio
async def test_retry_requires_authentication(
    client: AsyncClient,
    make_user,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(infra, owner.id, status=DocumentStatus.FAILED)

    response = await client.post(f"/api/documents/{document.id}/retry")

    assert response.status_code == 401
    infra.send_task.assert_not_called()


@pytest.mark.asyncio
async def test_retry_enqueue_failure_is_503_and_restores_failed_state(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(infra, owner.id, status=DocumentStatus.FAILED)
    infra.send_task.side_effect = RuntimeError("broker password sk-SECRET")

    response = await client.post(
        f"/api/documents/{document.id}/retry", headers=auth_headers(owner)
    )

    assert response.status_code == 503
    assert "sk-SECRET" not in response.text
    stored = reload_document(infra, document.id)
    assert DocumentStatus(str(stored.status)) is DocumentStatus.FAILED
    assert "sk-SECRET" not in (stored.error_message or "")
    assert "enqueue" in (stored.error_message or "").lower()


@pytest.mark.asyncio
async def test_retry_service_rejects_soft_deleted_row(
    db_session,
    make_user,
    infra: _TestInfrastructure,
) -> None:
    from app.core.exceptions import ResourceNotFoundError

    owner = await make_user()
    document = persist_document(infra, owner.id, status=DocumentStatus.FAILED)

    # The service defends itself even when callers bypass the ownership
    # dependency that normally filters deleted rows.
    update_document(infra, document.id, deleted_at=datetime.now(UTC))
    loaded = reload_document(infra, document.id)
    assert loaded is not None

    with pytest.raises(ResourceNotFoundError):
        await document_service.retry_document(db_session, loaded)
    infra.send_task.assert_not_called()
