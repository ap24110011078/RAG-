"""T060 — end-to-end document deletion integration tests.

These tests drive the *real* FastAPI application (routes, dependencies and
services) through the ASGI client supplied by ``tests/conftest.py``. The
underneath infrastructure is deliberately in-process:

* SQLite + ``FakeAsyncSession`` instead of PostgreSQL/pgvector;
* ``LocalStorage`` rooted in a temporary directory instead of cloud storage;
* a mocked Celery ``send_task`` and deterministic embedding/LLM providers.

Consequently they verify application-level deletion semantics (soft delete,
ownership, list/detail/status exclusion, retrieval exclusion, unchanged bytes
in storage) but do **not** exercise a real vector database, Redis or worker.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.db.models import Document, DocumentChunk, DocumentStatus
from app.rag.retriever import DocumentRetriever, RetrievalFilters
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.fake_providers import DeterministicEmbeddingProvider
from tests.helpers import reload_document


@pytest.fixture
def embedder() -> DeterministicEmbeddingProvider:
    return DeterministicEmbeddingProvider()


def _seed_documents(
    infra: _TestInfrastructure,
    owner_id: uuid.UUID,
    foreign_owner_id: uuid.UUID,
    embedder: DeterministicEmbeddingProvider,
) -> dict[str, uuid.UUID]:
    """Persist target, unrelated and foreign documents with searchable chunks."""
    specs = [
        ("target.pdf", owner_id, "Zephyr exclusive target phrase", None),
        ("unrelated.pdf", owner_id, "Quartz unrelated keepsakes", None),
        ("foreign.pdf", foreign_owner_id, "Foreign confidential payload", None),
    ]
    ids: dict[str, uuid.UUID] = {}
    session = infra.session_factory()
    try:
        for filename, owner, text, deleted_at in specs:
            storage_key = f"documents/{owner}/{filename}"
            infra.storage.save(storage_key, storage_key.encode())
            document = Document(
                owner_id=owner,
                filename=filename,
                content_hash=uuid.uuid5(uuid.NAMESPACE_URL, filename).hex,
                storage_path=storage_key,
                mime_type="application/pdf",
                file_size_bytes=len(storage_key),
                status=DocumentStatus.APPROVED,
                uploaded_at=datetime.now(UTC),
                processed_at=datetime.now(UTC),
                deleted_at=deleted_at,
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
                    chunk_metadata={"integration_fixture": True},
                    embedding=embedder.embed_query(text),
                    embedding_model=embedder.model_name,
                )
            )
            ids[filename] = document.id
        session.commit()
    finally:
        session.close()
    return ids


async def _retrieved_document_ids(
    db: Any,
    user_id: uuid.UUID,
    embedder: DeterministicEmbeddingProvider,
    document_ids: list[uuid.UUID],
) -> set[uuid.UUID]:
    retriever = DocumentRetriever(db, embedding_provider=embedder)
    filters = RetrievalFilters(user_id=user_id, document_ids=document_ids or None)
    semantic, keyword = await retriever.retrieve_all("fixture phrase", filters=filters)
    return {chunk.document_id for chunk in [*semantic, *keyword]}


@pytest.mark.asyncio
async def test_delete_flow_excludes_document_everywhere_but_keeps_row_and_file(
    infra: _TestInfrastructure,
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    owner = await make_user(email="owner@example.com")
    foreign = await make_user(email="foreign@example.com")
    ids = _seed_documents(infra, owner.id, foreign.id, embedder)
    headers = auth_headers(owner)

    # Pre-condition: both owned documents are visible through the real API.
    listing = await client.get("/api/documents", headers=headers)
    assert listing.status_code == 200
    listed_ids = {item["id"] for item in listing.json()["items"]}
    assert {str(ids["target.pdf"]), str(ids["unrelated.pdf"])} <= listed_ids

    detail = await client.get(f"/api/documents/{ids['target.pdf']}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["filename"] == "target.pdf"

    storage_key = f"documents/{owner.id}/target.pdf"
    original_bytes = infra.storage.get(storage_key)

    deletion = await client.delete(f"/api/documents/{ids['target.pdf']}", headers=headers)
    assert deletion.status_code == 204

    # Database: soft delete marks the row; it is not physically removed.
    stored = reload_document(infra, ids["target.pdf"])
    assert stored is not None
    assert stored.deleted_at is not None
    assert DocumentStatus(str(stored.status)) is DocumentStatus.APPROVED
    assert stored.storage_path == storage_key

    # Storage: the original bytes are retained (citation/history integrity).
    assert infra.storage.exists(storage_key)
    assert infra.storage.get(storage_key) == original_bytes

    # API: list/detail/status all exclude the deleted document.
    listing = await client.get("/api/documents", headers=headers)
    listed_ids = {item["id"] for item in listing.json()["items"]}
    assert str(ids["target.pdf"]) not in listed_ids
    assert str(ids["unrelated.pdf"]) in listed_ids
    target_path = f"/api/documents/{ids['target.pdf']}"
    assert (await client.get(target_path, headers=headers)).status_code == 404
    assert (await client.get(f"{target_path}/status", headers=headers)).status_code == 404

    # Retrieval: chunks of the deleted document are never returned.
    target_only = await _retrieved_document_ids(
        db_session, owner.id, embedder, [ids["target.pdf"]]
    )
    assert target_only == set()
    unrelated = await _retrieved_document_ids(
        db_session, owner.id, embedder, [ids["unrelated.pdf"]]
    )
    assert ids["unrelated.pdf"] in unrelated

    # Chat API: asking with the deleted ID in scope never cites that document.
    chat = await client.post(
        "/api/chat/query",
        json={
            "query": "Zephyr exclusive target phrase",
            "document_ids": [str(ids["target.pdf"])],
        },
        headers=headers,
    )
    assert chat.status_code == 200
    cited = {citation["document_id"] for citation in chat.json()["citations"]}
    assert str(ids["target.pdf"]) not in cited


@pytest.mark.asyncio
async def test_foreign_user_cannot_delete_and_unrelated_documents_are_untouched(
    infra: _TestInfrastructure,
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    owner = await make_user(email="owner2@example.com")
    intruder = await make_user(email="intruder@example.com")
    ids = _seed_documents(infra, owner.id, intruder.id, embedder)

    response = await client.delete(
        f"/api/documents/{ids['target.pdf']}", headers=auth_headers(intruder)
    )
    assert response.status_code == 403

    # Nothing changed for either user.
    assert reload_document(infra, ids["target.pdf"]).deleted_at is None
    assert reload_document(infra, ids["unrelated.pdf"]).deleted_at is None
    assert reload_document(infra, ids["foreign.pdf"]).deleted_at is None

    owner_list = await client.get("/api/documents", headers=auth_headers(owner))
    assert {item["id"] for item in owner_list.json()["items"]} == {
        str(ids["target.pdf"]),
        str(ids["unrelated.pdf"]),
    }


@pytest.mark.asyncio
async def test_missing_and_repeated_deletion_are_404(
    infra: _TestInfrastructure,
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    owner = await make_user(email="owner3@example.com")
    foreign = await make_user(email="foreign3@example.com")
    ids = _seed_documents(infra, owner.id, foreign.id, embedder)
    headers = auth_headers(owner)

    assert (
        await client.delete(f"/api/documents/{uuid.uuid4()}", headers=headers)
    ).status_code == 404
    assert (
        await client.delete(f"/api/documents/{ids['unrelated.pdf']}", headers=headers)
    ).status_code == 204
    assert (
        await client.delete(f"/api/documents/{ids['unrelated.pdf']}", headers=headers)
    ).status_code == 404

    # The target document was never touched.
    assert reload_document(infra, ids["target.pdf"]).deleted_at is None


@pytest.mark.asyncio
async def test_deleted_document_is_excluded_from_all_scopes(
    infra: _TestInfrastructure,
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    """A document deleted before retrieval is invisible even when explicitly listed."""
    owner = await make_user(email="owner4@example.com")
    foreign = await make_user(email="foreign4@example.com")
    ids = _seed_documents(infra, owner.id, foreign.id, embedder)

    # Pre-delete retrieval sees it; post-delete retrieval does not, for every
    # combination of scope (none, single, multiple).
    all_ids = list(ids.values())
    before = await _retrieved_document_ids(db_session, owner.id, embedder, all_ids)
    assert ids["target.pdf"] in before

    deleted = await client.delete(
        f"/api/documents/{ids['target.pdf']}", headers=auth_headers(owner)
    )
    assert deleted.status_code == 204

    row = (
        await db_session.execute(select(Document).where(Document.id == ids["target.pdf"]))
    ).scalar_one()
    assert row.deleted_at is not None

    for scope in (None, [ids["target.pdf"]], [ids["target.pdf"], ids["unrelated.pdf"]]):
        after = await _retrieved_document_ids(
            db_session, owner.id, embedder, scope or []
        )
        assert ids["target.pdf"] not in after
    foreign_scope = await _retrieved_document_ids(
        db_session, foreign.id, embedder, [ids["foreign.pdf"]]
    )
    assert ids["foreign.pdf"] in foreign_scope
