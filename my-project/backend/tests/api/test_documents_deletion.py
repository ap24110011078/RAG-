"""API tests for document deletion (T034).

Task: T034 — API tests for deletion.
Spec: FR-023 (delete documents), FR-024 (deleted documents stop contributing
to retrieval), FR-029 (ownership), plan.md §4 (soft-delete semantics).

Deletion is a soft delete: the row and original file are retained so historical
citations stay valid, while listings and id-addressed endpoints treat the
document as gone.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from httpx import AsyncClient

from app.db.models import DocumentStatus
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.helpers import persist_document, reload_document


@pytest.mark.asyncio
async def test_delete_soft_deletes_and_returns_204(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(infra, owner.id, filename="disposable.pdf")

    response = await client.delete(
        f"/api/documents/{document.id}", headers=auth_headers(owner)
    )

    assert response.status_code == 204
    assert response.content == b""

    stored = reload_document(infra, document.id)
    assert stored is not None, "the row must be retained for citation history"
    assert stored.deleted_at is not None
    assert stored.filename == "disposable.pdf"


@pytest.mark.asyncio
async def test_deleted_document_disappears_from_listings(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    kept = persist_document(infra, owner.id, filename="kept.pdf")
    document = persist_document(infra, owner.id, filename="removed.pdf")

    await client.delete(
        f"/api/documents/{document.id}", headers=auth_headers(owner)
    )
    response = await client.get("/api/documents", headers=auth_headers(owner))

    payload = response.json()
    assert payload["total"] == 1
    assert [item["id"] for item in payload["items"]] == [str(kept.id)]


@pytest.mark.asyncio
async def test_deleted_document_is_no_longer_retrievable(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(infra, owner.id)
    headers = auth_headers(owner)

    assert (
        await client.delete(f"/api/documents/{document.id}", headers=headers)
    ).status_code == 204

    detail = await client.get(f"/api/documents/{document.id}", headers=headers)
    status = await client.get(
        f"/api/documents/{document.id}/status", headers=headers
    )
    assert detail.status_code == 404
    assert status.status_code == 404


@pytest.mark.asyncio
async def test_deleting_twice_returns_404(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(infra, owner.id)
    headers = auth_headers(owner)

    assert (
        await client.delete(f"/api/documents/{document.id}", headers=headers)
    ).status_code == 204
    second = await client.delete(
        f"/api/documents/{document.id}", headers=headers
    )

    assert second.status_code == 404


@pytest.mark.asyncio
async def test_delete_of_another_users_document_is_forbidden(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    stranger = await make_user("stranger@example.com")
    document = persist_document(infra, owner.id)

    response = await client.delete(
        f"/api/documents/{document.id}", headers=auth_headers(stranger)
    )

    assert response.status_code == 403
    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.deleted_at is None, "a forbidden request must not delete the row"


@pytest.mark.asyncio
async def test_delete_missing_document_returns_404(
    client: AsyncClient,
    make_user,
    auth_headers,
) -> None:
    owner = await make_user()

    response = await client.delete(
        f"/api/documents/{uuid.uuid4()}", headers=auth_headers(owner)
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_delete_preserves_processing_status(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(
        infra,
        owner.id,
        status=DocumentStatus.APPROVED,
        processed_at=datetime.now(UTC),
    )

    await client.delete(
        f"/api/documents/{document.id}", headers=auth_headers(owner)
    )

    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.APPROVED
    assert stored.processed_at is not None
    assert stored.deleted_at is not None


@pytest.mark.asyncio
async def test_delete_requires_authentication(
    client: AsyncClient,
    make_user,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(infra, owner.id)

    response = await client.delete(f"/api/documents/{document.id}")

    assert response.status_code == 401
    stored = reload_document(infra, document.id)
    assert stored is not None
    assert stored.deleted_at is None
