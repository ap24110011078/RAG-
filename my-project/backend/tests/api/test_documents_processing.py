"""API tests for document processing lifecycle (T032).

Task: T032 — API tests for document processing.
Spec: FR-004 (immediate upload acknowledgement), FR-005 (processing status),
FR-007 – FR-012 (pipeline output is not exposed until processing completes).

The worker itself is implemented in T042; these tests drive the real status
transitions through :class:`DocumentService` and verify the *API contract* that
the frontend polls (``GET /documents/{id}/status``).
"""

from __future__ import annotations

import uuid

import pytest
from httpx import AsyncClient

from app.db.models import Document
from app.services.document_service import DOCUMENT_PROCESSING_TASK, document_service
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.helpers import upload_pdf


async def _load(db_session, document_id: str) -> Document:
    document = await db_session.get(Document, uuid.UUID(document_id))
    assert document is not None
    return document


@pytest.mark.asyncio
async def test_upload_acknowledges_immediately_and_enqueues_processing(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    user = await make_user()
    headers = auth_headers(user)

    response = await upload_pdf(client, headers, filename="report.pdf")

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "UPLOADED"
    assert body["is_duplicate"] is False
    assert body["task_id"]
    assert body["processed_at"] is None
    assert body["error_message"] is None

    infra.send_task.assert_called_once_with(
        DOCUMENT_PROCESSING_TASK, args=[body["id"]]
    )

    status_response = await client.get(
        f"/api/documents/{body['id']}/status", headers=headers
    )
    assert status_response.status_code == 200
    assert status_response.json() == {
        "id": body["id"],
        "status": "UPLOADED",
        "error_message": None,
        "processed_at": None,
    }


@pytest.mark.asyncio
async def test_document_transitions_processing_then_approved(
    client: AsyncClient,
    make_user,
    auth_headers,
    db_session,
) -> None:
    user = await make_user()
    headers = auth_headers(user)
    document_id = (await upload_pdf(client, headers)).json()["id"]

    document = await _load(db_session, document_id)
    await document_service.mark_processing(db_session, document)

    processing = await client.get(
        f"/api/documents/{document_id}/status", headers=headers
    )
    assert processing.status_code == 200
    assert processing.json()["status"] == "PROCESSING"
    assert processing.json()["processed_at"] is None

    await document_service.mark_approved(db_session, document)

    approved = await client.get(
        f"/api/documents/{document_id}/status", headers=headers
    )
    assert approved.status_code == 200
    payload = approved.json()
    assert payload["status"] == "APPROVED"
    assert payload["processed_at"] is not None
    assert payload["error_message"] is None

    detail = await client.get(f"/api/documents/{document_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["status"] == "APPROVED"
    assert detail.json()["processed_at"] is not None


@pytest.mark.asyncio
async def test_failed_processing_exposes_error_message(
    client: AsyncClient,
    make_user,
    auth_headers,
    db_session,
) -> None:
    user = await make_user()
    headers = auth_headers(user)
    document_id = (await upload_pdf(client, headers)).json()["id"]

    document = await _load(db_session, document_id)
    await document_service.mark_processing(db_session, document)
    await document_service.mark_failed(
        db_session, document, "PDF contains no extractable text"
    )

    status_response = await client.get(
        f"/api/documents/{document_id}/status", headers=headers
    )
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "FAILED"
    assert (
        status_response.json()["error_message"]
        == "PDF contains no extractable text"
    )
    assert status_response.json()["processed_at"] is None

    detail = await client.get(f"/api/documents/{document_id}", headers=headers)
    assert detail.json()["status"] == "FAILED"
    assert detail.json()["error_message"] == "PDF contains no extractable text"


@pytest.mark.asyncio
async def test_retry_clears_previous_error_message(
    client: AsyncClient,
    make_user,
    auth_headers,
    db_session,
) -> None:
    user = await make_user()
    headers = auth_headers(user)
    document_id = (await upload_pdf(client, headers)).json()["id"]

    document = await _load(db_session, document_id)
    await document_service.mark_failed(db_session, document, "transient OCR failure")
    await document_service.mark_processing(db_session, document)

    response = await client.get(
        f"/api/documents/{document_id}/status", headers=headers
    )
    assert response.json()["status"] == "PROCESSING"
    assert response.json()["error_message"] is None


@pytest.mark.asyncio
async def test_processing_status_is_owner_scoped(
    client: AsyncClient,
    make_user,
    auth_headers,
) -> None:
    owner = await make_user("owner@example.com")
    stranger = await make_user("stranger@example.com")
    document_id = (await upload_pdf(client, auth_headers(owner))).json()["id"]

    response = await client.get(
        f"/api/documents/{document_id}/status", headers=auth_headers(stranger)
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_processing_endpoints_require_authentication(client: AsyncClient) -> None:
    missing = uuid.uuid4()

    assert (await client.get(f"/api/documents/{missing}/status")).status_code == 401
    assert (await client.get(f"/api/documents/{missing}")).status_code == 401
