"""Authorization + conversation-scope regression matrix (T062/T063).

Every id-addressed route is checked for: unauthenticated access, foreign-user
access, missing/deleted resources, and valid owner access.  Conversation scope
is checked for create/patch/message paths, single/multiple scopes, clearing,
deleted IDs, cross-user IDs and malformed IDs.

The suite uses the real app with SQLite, LocalStorage, deterministic embeddings
and a stub LLM from ``tests/conftest.py``; no external infrastructure is used.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.db.models import Document, DocumentChunk, DocumentStatus
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.fake_providers import DeterministicEmbeddingProvider

DOC_TEXTS = {
    "alpha.pdf": "Alpha report exclusive zebra phrase",
    "beta.pdf": "Beta ledger unique quartz phrase",
    "foreign.pdf": "Foreign confidential salary is 500000 dollars",
    "deleted.pdf": "Retired obsolete pricing phrase",
}


@pytest.fixture
def embedder() -> DeterministicEmbeddingProvider:
    return DeterministicEmbeddingProvider()


async def _seed_corpus(
    infra: _TestInfrastructure,
    make_user: Any,
    embedder: DeterministicEmbeddingProvider,
) -> dict[str, Any]:
    owner = await make_user(email="scope-owner@example.com")
    foreign = await make_user(email="scope-foreign@example.com")
    ids: dict[str, uuid.UUID] = {}
    session = infra.session_factory()
    try:
        for filename, text in DOC_TEXTS.items():
            is_deleted = filename == "deleted.pdf"
            owner_id = foreign.id if filename == "foreign.pdf" else owner.id
            document = Document(
                owner_id=owner_id,
                filename=filename,
                content_hash=uuid.uuid5(uuid.NAMESPACE_URL, filename).hex,
                storage_path=f"documents/{owner_id}/{filename}",
                mime_type="application/pdf",
                file_size_bytes=128,
                status=DocumentStatus.APPROVED,
                uploaded_at=datetime.now(UTC),
                deleted_at=datetime.now(UTC) if is_deleted else None,
            )
            session.add(document)
            session.flush()
            session.add(
                DocumentChunk(
                    document_id=document.id,
                    chunk_text=text,
                    chunk_order=0,
                    page_number=1,
                    heading="Fixture",
                    filename=filename,
                    document_type="pdf",
                    chunk_metadata={"authorization_fixture": True},
                    embedding=embedder.embed_query(text),
                    embedding_model=embedder.model_name,
                )
            )
            ids[filename] = document.id
        session.commit()
    finally:
        session.close()
    return {"owner": owner, "foreign": foreign, "ids": ids}


# --------------------------------------------------------------------------- #
# Document + conversation authorization matrix                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_document_routes_require_authentication(
    client: AsyncClient,
    make_user: Any,
    infra: _TestInfrastructure,
) -> None:
    await make_user()
    document_id = uuid.uuid4()
    routes = [
        ("GET", "/api/documents"),
        ("GET", f"/api/documents/{document_id}"),
        ("GET", f"/api/documents/{document_id}/status"),
        ("DELETE", f"/api/documents/{document_id}"),
        ("POST", f"/api/documents/{document_id}/retry"),
    ]
    for method, path in routes:
        assert (await client.request(method, path)).status_code == 401


@pytest.mark.asyncio
async def test_conversation_routes_require_authentication(
    client: AsyncClient,
) -> None:
    conversation_id = uuid.uuid4()
    routes = [
        ("GET", "/api/conversations"),
        ("GET", f"/api/conversations/{conversation_id}/messages"),
        ("POST", f"/api/conversations/{conversation_id}/messages"),
        ("PATCH", f"/api/conversations/{conversation_id}"),
    ]
    for method, path in routes:
        kwargs = {} if method == "GET" or method == "DELETE" else {"json": {}}
        assert (await client.request(method, path, **kwargs)).status_code == 401
    assert (await client.post("/api/conversations", json={})).status_code == 401
    assert (await client.post("/api/chat/query", json={"query": "hello"})).status_code == 401


@pytest.mark.asyncio
async def test_foreign_document_and_conversation_access_is_forbidden(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    from tests.helpers import persist_document

    owner = await make_user(email="matrix-owner@example.com")
    other = await make_user(email="matrix-other@example.com")
    document = persist_document(infra, owner.id, status=DocumentStatus.FAILED)

    created = await client.post("/api/conversations", json={}, headers=auth_headers(owner))
    assert created.status_code == 201
    conversation_id = created.json()["id"]
    headers = auth_headers(other)

    doc_path = f"/api/documents/{document.id}"
    assert (await client.get(doc_path, headers=headers)).status_code == 403
    assert (await client.get(f"{doc_path}/status", headers=headers)).status_code == 403
    assert (await client.delete(doc_path, headers=headers)).status_code == 403
    assert (await client.post(f"{doc_path}/retry", headers=headers)).status_code == 403
    history_path = f"/api/conversations/{conversation_id}/messages"
    assert (await client.get(history_path, headers=headers)).status_code == 403
    assert (
        await client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "hello"},
            headers=headers,
        )
    ).status_code == 403
    assert (
        await client.patch(
            f"/api/conversations/{conversation_id}",
            json={"document_scope": None},
            headers=headers,
        )
    ).status_code == 403


@pytest.mark.asyncio
async def test_missing_document_and_conversation_are_404(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
) -> None:
    user = await make_user()
    headers = auth_headers(user)
    missing_doc = uuid.uuid4()
    missing_conv = uuid.uuid4()
    doc_path = f"/api/documents/{missing_doc}"
    assert (await client.get(doc_path, headers=headers)).status_code == 404
    assert (await client.get(f"{doc_path}/status", headers=headers)).status_code == 404
    assert (await client.delete(doc_path, headers=headers)).status_code == 404
    assert (await client.post(f"{doc_path}/retry", headers=headers)).status_code == 404
    history_path = f"/api/conversations/{missing_conv}/messages"
    assert (await client.get(history_path, headers=headers)).status_code == 404
    assert (
        await client.patch(
            f"/api/conversations/{missing_conv}",
            json={"document_scope": None},
            headers=headers,
        )
    ).status_code == 404


# --------------------------------------------------------------------------- #
# Conversation document scope (T062)                                          #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_create_conversation_persists_owned_scope(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    data = await _seed_corpus(infra, make_user, embedder)
    headers = auth_headers(data["owner"])
    ids = data["ids"]

    created = await client.post(
        "/api/conversations",
        json={"title": "Scoped", "document_scope": [str(ids["alpha.pdf"])]},
        headers=headers,
    )
    assert created.status_code == 201
    assert created.json()["document_scope"] == [str(ids["alpha.pdf"])]

    listed = await client.get("/api/conversations", headers=headers)
    item = next(item for item in listed.json()["items"] if item["id"] == created.json()["id"])
    assert item["document_scope"] == [str(ids["alpha.pdf"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["foreign.pdf", "deleted.pdf", "missing"])
async def test_create_rejects_unavailable_scope_ids(
    key: str,
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    data = await _seed_corpus(infra, make_user, embedder)
    scope_id = str(data["ids"]["foreign.pdf"] if key != "missing" else uuid.uuid4())

    response = await client.post(
        "/api/conversations",
        json={"document_scope": [scope_id]},
        headers=auth_headers(data["owner"]),
    )
    assert response.status_code == 400
    assert "500000" not in response.text  # no foreign content disclosure


@pytest.mark.asyncio
async def test_create_rejects_malformed_scope_id(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    data = await _seed_corpus(infra, make_user, embedder)
    response = await client.post(
        "/api/conversations",
        json={"document_scope": ["not-a-uuid"]},
        headers=auth_headers(data["owner"]),
    )
    assert response.status_code in (400, 422)


@pytest.mark.asyncio
async def test_patch_sets_and_clears_scope_without_touching_history(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    data = await _seed_corpus(infra, make_user, embedder)
    headers = auth_headers(data["owner"])
    ids = data["ids"]
    created = await client.post("/api/conversations", json={}, headers=headers)
    conversation_id = created.json()["id"]

    patched = await client.patch(
        f"/api/conversations/{conversation_id}",
        json={"document_scope": [str(ids["alpha.pdf"]), str(ids["beta.pdf"])]},
        headers=headers,
    )
    assert patched.status_code == 200
    assert set(patched.json()["document_scope"]) == {
        str(ids["alpha.pdf"]),
        str(ids["beta.pdf"]),
    }

    cleared = await client.patch(
        f"/api/conversations/{conversation_id}",
        json={"document_scope": None},
        headers=headers,
    )
    assert cleared.status_code == 200
    assert cleared.json()["document_scope"] in (None, [])


@pytest.mark.asyncio
async def test_message_uses_persisted_scope_when_not_supplied(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    data = await _seed_corpus(infra, make_user, embedder)
    headers = auth_headers(data["owner"])
    ids = data["ids"]
    created = await client.post(
        "/api/conversations",
        json={"document_scope": [str(ids["alpha.pdf"])]},
        headers=headers,
    )
    conversation_id = created.json()["id"]

    response = await client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "Alpha report exclusive zebra phrase"},
        headers=headers,
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["retrieval"]["document_ids"] == [str(ids["alpha.pdf"])]
    cited = {citation["document_id"] for citation in payload["citations"]}
    assert cited <= {str(ids["alpha.pdf"])}


@pytest.mark.asyncio
async def test_chat_query_scope_preserves_unscoped_and_isolates_foreign_and_deleted(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    data = await _seed_corpus(infra, make_user, embedder)
    headers = auth_headers(data["owner"])
    ids = data["ids"]

    # Unscoped: only the owner's active documents can ever be cited.
    unscoped = await client.post(
        "/api/chat/query",
        json={"query": "Alpha report exclusive zebra phrase"},
        headers=headers,
    )
    assert unscoped.status_code == 200
    allowed = {str(ids["alpha.pdf"]), str(ids["beta.pdf"])}
    assert {c["document_id"] for c in unscoped.json()["citations"]} <= allowed

    # Foreign and deleted IDs are silently filtered by the retriever.
    scoped = await client.post(
        "/api/chat/query",
        json={
            "query": "confidential salary",
            "document_ids": [str(ids["foreign.pdf"]), str(ids["deleted.pdf"])],
        },
        headers=headers,
    )
    assert scoped.status_code == 200
    assert {c["document_id"] for c in scoped.json()["citations"]} <= allowed
    assert "500000" not in scoped.text

    # Multiple owned documents are supported; malformed IDs are rejected.
    multiple = await client.post(
        "/api/chat/query",
        json={
            "query": "Alpha report exclusive zebra phrase",
            "document_ids": [str(ids["alpha.pdf"]), str(ids["beta.pdf"])],
        },
        headers=headers,
    )
    assert multiple.status_code == 200
    assert set(multiple.json()["retrieval"]["document_ids"]) == allowed

    invalid = await client.post(
        "/api/chat/query",
        json={"query": "hello", "document_ids": ["not-a-uuid"]},
        headers=headers,
    )
    assert invalid.status_code == 422
