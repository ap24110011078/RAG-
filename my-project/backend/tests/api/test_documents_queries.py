"""API tests for document listing, detail, and status (T033).

Task: T033 — API tests for list/detail/status.
Spec: FR-005 (status), FR-029 (user isolation), plan.md §4 (pagination).

Fixtures persist documents directly because upload behaviour is covered by
T019 and the processing lifecycle by T032; these tests isolate the read-side
contracts the documents screen depends on.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient

from app.db.models import DocumentStatus
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.helpers import persist_document


@pytest.mark.asyncio
async def test_list_returns_owner_documents_newest_first(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    base = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    oldest = persist_document(
        infra, owner.id, filename="oldest.pdf", uploaded_at=base
    )
    newest = persist_document(
        infra, owner.id, filename="newest.pdf", uploaded_at=base + timedelta(hours=2)
    )
    middle = persist_document(
        infra, owner.id, filename="middle.pdf", uploaded_at=base + timedelta(hours=1)
    )
    persist_document(infra, other.id, filename="foreign.pdf", uploaded_at=base)

    response = await client.get("/api/documents", headers=auth_headers(owner))

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 3
    assert payload["page"] == 1
    assert payload["page_size"] == 20
    assert [item["id"] for item in payload["items"]] == [
        str(newest.id),
        str(middle.id),
        str(oldest.id),
    ]
    for item in payload["items"]:
        assert item["status"] == "UPLOADED"
        assert set(item) >= {
            "id",
            "filename",
            "content_hash",
            "status",
            "mime_type",
            "file_size_bytes",
            "uploaded_at",
            "processed_at",
            "error_message",
        }


@pytest.mark.asyncio
async def test_list_paginates_with_total_count(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    base = datetime(2026, 2, 1, tzinfo=UTC)
    documents = [
        persist_document(
            infra,
            owner.id,
            filename=f"doc-{index}.pdf",
            uploaded_at=base + timedelta(minutes=index),
        )
        for index in range(5)
    ]

    response = await client.get(
        "/api/documents?page=2&page_size=2", headers=auth_headers(owner)
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 5
    assert payload["page"] == 2
    assert payload["page_size"] == 2
    assert [item["id"] for item in payload["items"]] == [
        str(documents[2].id),
        str(documents[1].id),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    ["page=0", "page_size=0", "page_size=101", "page=abc"],
)
async def test_list_rejects_invalid_pagination(
    client: AsyncClient,
    make_user,
    auth_headers,
    query: str,
) -> None:
    owner = await make_user()

    response = await client.get(
        f"/api/documents?{query}", headers=auth_headers(owner)
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_list_excludes_soft_deleted_documents(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    kept = persist_document(infra, owner.id, filename="kept.pdf")
    persist_document(
        infra,
        owner.id,
        filename="deleted.pdf",
        deleted_at=datetime.now(UTC),
    )

    response = await client.get("/api/documents", headers=auth_headers(owner))

    payload = response.json()
    assert payload["total"] == 1
    assert [item["id"] for item in payload["items"]] == [str(kept.id)]


@pytest.mark.asyncio
async def test_list_requires_authentication(client: AsyncClient) -> None:
    response = await client.get("/api/documents")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_detail_returns_document_metadata(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    uploaded_at = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
    processed_at = datetime(2026, 3, 4, 5, 10, 0, tzinfo=UTC)
    document = persist_document(
        infra,
        owner.id,
        filename="contract.pdf",
        status=DocumentStatus.APPROVED,
        uploaded_at=uploaded_at,
        processed_at=processed_at,
        content_hash="abc123",
    )

    response = await client.get(
        f"/api/documents/{document.id}", headers=auth_headers(owner)
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == str(document.id)
    assert payload["filename"] == "contract.pdf"
    assert payload["content_hash"] == "abc123"
    assert payload["status"] == "APPROVED"
    assert payload["mime_type"] == "application/pdf"
    assert payload["processed_at"] is not None
    assert payload["error_message"] is None


@pytest.mark.asyncio
async def test_detail_missing_document_returns_404(
    client: AsyncClient,
    make_user,
    auth_headers,
) -> None:
    owner = await make_user()

    response = await client.get(
        f"/api/documents/{uuid.uuid4()}", headers=auth_headers(owner)
    )

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


@pytest.mark.asyncio
async def test_detail_of_another_users_document_is_forbidden(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    stranger = await make_user("stranger@example.com")
    document = persist_document(infra, owner.id)

    response = await client.get(
        f"/api/documents/{document.id}", headers=auth_headers(stranger)
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_detail_of_soft_deleted_document_returns_404(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(
        infra, owner.id, deleted_at=datetime.now(UTC)
    )

    response = await client.get(
        f"/api/documents/{document.id}", headers=auth_headers(owner)
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_detail_rejects_malformed_uuid(
    client: AsyncClient,
    make_user,
    auth_headers,
) -> None:
    owner = await make_user()

    response = await client.get(
        "/api/documents/not-a-uuid", headers=auth_headers(owner)
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_status_reports_failure_details(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    document = persist_document(
        infra,
        owner.id,
        status=DocumentStatus.FAILED,
        error_message="Parser rejected the PDF",
    )

    response = await client.get(
        f"/api/documents/{document.id}/status", headers=auth_headers(owner)
    )

    assert response.status_code == 200
    assert response.json() == {
        "id": str(document.id),
        "status": "FAILED",
        "error_message": "Parser rejected the PDF",
        "processed_at": None,
    }


@pytest.mark.asyncio
async def test_status_of_another_users_document_is_forbidden(
    client: AsyncClient,
    make_user,
    auth_headers,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    stranger = await make_user("stranger@example.com")
    document = persist_document(infra, owner.id)

    response = await client.get(
        f"/api/documents/{document.id}/status", headers=auth_headers(stranger)
    )

    assert response.status_code == 403
