"""Document management and access-control API tests (T058).

Uses the production routes and authorization dependencies.  Rows are persisted
directly so these tests isolate list/status/delete authorization semantics
from upload and worker behavior covered elsewhere.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.db.models import DocumentStatus
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.helpers import persist_document, reload_document


@pytest.mark.asyncio
async def test_list_is_owner_scoped_and_excludes_deleted_documents(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    visible = persist_document(infra, owner.id, filename="visible.pdf")
    persist_document(infra, owner.id, filename="deleted.pdf", deleted_at=datetime.now(UTC))
    persist_document(infra, other.id, filename="foreign.pdf")

    response = await client.get("/api/documents", headers=auth_headers(owner))

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert [item["id"] for item in body["items"]] == [str(visible.id)]
    assert body["items"][0]["filename"] == "visible.pdf"


@pytest.mark.asyncio
async def test_status_access_is_owner_only(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    document = persist_document(
        infra,
        owner.id,
        status=DocumentStatus.FAILED,
        error_message="OCR failed",
    )

    owner_response = await client.get(
        f"/api/documents/{document.id}/status",
        headers=auth_headers(owner),
    )
    foreign_response = await client.get(
        f"/api/documents/{document.id}/status",
        headers=auth_headers(other),
    )
    missing_response = await client.get(
        f"/api/documents/{uuid.uuid4()}/status",
        headers=auth_headers(owner),
    )

    assert owner_response.status_code == 200
    assert owner_response.json()["status"] == "FAILED"
    assert owner_response.json()["error_message"] == "OCR failed"
    assert foreign_response.status_code == 403
    assert missing_response.status_code == 404


@pytest.mark.asyncio
async def test_delete_requires_ownership_and_soft_deletes(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    document = persist_document(infra, owner.id, filename="delete-me.pdf")

    foreign = await client.delete(
        f"/api/documents/{document.id}",
        headers=auth_headers(other),
    )
    assert foreign.status_code == 403

    deleted = await client.delete(
        f"/api/documents/{document.id}",
        headers=auth_headers(owner),
    )
    assert deleted.status_code == 204
    assert reload_document(infra, document.id).deleted_at is not None

    hidden = await client.get(
        f"/api/documents/{document.id}",
        headers=auth_headers(owner),
    )
    again = await client.delete(
        f"/api/documents/{document.id}",
        headers=auth_headers(owner),
    )
    assert hidden.status_code == 404
    assert again.status_code == 404


@pytest.mark.asyncio
async def test_deleted_document_status_is_not_accessible(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(
        infra,
        owner.id,
        deleted_at=datetime.now(UTC),
        status=DocumentStatus.APPROVED,
    )

    response = await client.get(
        f"/api/documents/{document.id}/status",
        headers=auth_headers(owner),
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_document_management_requires_authentication(client: AsyncClient) -> None:
    response = await client.get("/api/documents")

    assert response.status_code in {401, 403}
