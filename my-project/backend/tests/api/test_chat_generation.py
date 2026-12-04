"""Chat generation, grounding, citations and conversation flow tests (T052–T055)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from httpx import AsyncClient

from app.db.models import Document, DocumentChunk, DocumentStatus
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.helpers import persist_document


def seed_chunk(
    infra: _TestInfrastructure,
    *,
    owner_id: uuid.UUID,
    text: str,
    filename: str = "annual-report.pdf",
    page_number: int = 4,
    heading: str = "Revenue",
    document: Document | None = None,
) -> tuple[Document, DocumentChunk]:
    """Persist an approved document and one searchable chunk."""
    if document is None:
        document = persist_document(
            infra,
            owner_id,
            filename=filename,
            status=DocumentStatus.APPROVED,
        )
    session = infra.session_factory()
    try:
        chunk = DocumentChunk(
            document_id=document.id,
            chunk_text=text,
            chunk_order=0,
            page_number=page_number,
            heading=heading,
            filename=filename,
            document_type="pdf",
            chunk_metadata={"test": True},
            embedding=None,
            embedding_model=None,
        )
        session.add(chunk)
        session.commit()
        session.refresh(chunk)
        session.expunge(chunk)
    finally:
        session.close()
    return document, chunk


def _query_headers(user: Any, auth_headers: Any) -> dict[str, str]:
    return auth_headers(user)


@pytest.mark.asyncio
async def test_chat_query_returns_citations_with_source_metadata(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    user = await make_user()
    document, chunk = seed_chunk(
        infra,
        owner_id=user.id,
        text="Revenue increased by ten percent in the fourth quarter.",
        filename="annual-report.pdf",
        page_number=4,
        heading="Financial results",
    )

    response = await client.post(
        "/api/chat/query",
        json={"query": "What happened to revenue?", "document_ids": [str(document.id)]},
        headers=_query_headers(user, auth_headers),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The evidence supports this answer [1]."
    assert body["standalone_query"] == "What happened to revenue?"
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    assert citation["index"] == 1
    assert citation["chunk_id"] == str(chunk.id)
    assert citation["document_id"] == str(document.id)
    assert citation["filename"] == "annual-report.pdf"
    assert citation["page_number"] == 4
    assert citation["heading"] == "Financial results"
    assert citation["snippet"].startswith("Revenue increased")
    assert body["retrieval"]["evidence_count"] == 1
    assert body["retrieval"]["provider"] == "test"
    assert body["retrieval"]["model"] == "test-llm"
    assert body["retrieval"]["document_ids"] == [str(document.id)]


@pytest.mark.asyncio
async def test_chat_query_never_leaks_other_users_evidence(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    seed_chunk(
        infra,
        owner_id=other.id,
        text="Project Falcon revenue is strictly confidential.",
    )

    response = await client.post(
        "/api/chat/query",
        json={"query": "What is the Project Falcon revenue?"},
        headers=_query_headers(owner, auth_headers),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["citations"] == []
    assert body["answer"] == "I could not find an answer in the provided documents."
    assert body["retrieval"]["reason"] == "no_evidence"
    assert "confidential" not in body["answer"].lower()


@pytest.mark.asyncio
async def test_chat_query_document_scope_filters_retrieval(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    user = await make_user()
    revenue_doc, _ = seed_chunk(
        infra,
        owner_id=user.id,
        text="Revenue grew year over year.",
        filename="revenue.pdf",
    )
    cost_doc, _ = seed_chunk(
        infra,
        owner_id=user.id,
        text="Operating costs remained flat.",
        filename="costs.pdf",
    )

    matching = await client.post(
        "/api/chat/query",
        json={"query": "revenue", "document_ids": [str(revenue_doc.id)]},
        headers=_query_headers(user, auth_headers),
    )
    excluded = await client.post(
        "/api/chat/query",
        json={"query": "revenue", "document_ids": [str(cost_doc.id)]},
        headers=_query_headers(user, auth_headers),
    )

    assert matching.json()["citations"][0]["document_id"] == str(revenue_doc.id)
    assert excluded.json()["citations"] == []
    assert excluded.json()["retrieval"]["reason"] == "no_evidence"


@pytest.mark.asyncio
async def test_conversation_follow_up_is_rewritten_and_persisted(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    user = await make_user()
    seed_chunk(
        infra,
        owner_id=user.id,
        text="Revenue increased by ten percent and margins improved.",
        filename="annual-report.pdf",
        page_number=7,
        heading="Performance",
    )
    headers = _query_headers(user, auth_headers)
    created = await client.post("/api/conversations", json={}, headers=headers)
    conversation_id = created.json()["id"]

    first = await client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "What happened to revenue?"},
        headers=headers,
    )
    follow_up = await client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "How did it change?"},
        headers=headers,
    )

    assert first.status_code == 201
    assert follow_up.status_code == 201
    assert first.json()["standalone_query"] == "What happened to revenue?"
    assert follow_up.json()["standalone_query"] == (
        "What happened to revenue? How did it change?"
    )
    assert follow_up.json()["citations"][0]["page_number"] == 7

    history = await client.get(
        f"/api/conversations/{conversation_id}/messages",
        headers=headers,
    )
    assert history.status_code == 200
    items = history.json()["items"]
    assert [item["role"] for item in items] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert items[0]["standalone_query"] == "What happened to revenue?"
    assert items[2]["standalone_query"] == (
        "What happened to revenue? How did it change?"
    )
    assert items[3]["citations"]
    assert items[3]["retrieval"]["evidence_count"] >= 1


@pytest.mark.asyncio
async def test_conversation_ownership_and_missing_resources(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    created = await client.post(
        "/api/conversations",
        json={"title": "Private"},
        headers=auth_headers(owner),
    )
    conversation_id = created.json()["id"]

    foreign_read = await client.get(
        f"/api/conversations/{conversation_id}/messages",
        headers=auth_headers(other),
    )
    foreign_write = await client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "Show me the private data."},
        headers=auth_headers(other),
    )
    missing = await client.post(
        f"/api/conversations/{uuid.uuid4()}/messages",
        json={"content": "Hello"},
        headers=auth_headers(owner),
    )

    assert foreign_read.status_code == 403
    assert foreign_write.status_code == 403
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_conversation_list_is_owned_and_paginated(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    for title in ("First", "Second"):
        await client.post(
            "/api/conversations",
            json={"title": title},
            headers=auth_headers(owner),
        )
    await client.post(
        "/api/conversations",
        json={"title": "Foreign"},
        headers=auth_headers(other),
    )

    response = await client.get(
        "/api/conversations?page=1&page_size=1",
        headers=auth_headers(owner),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert body["page"] == 1
    assert body["page_size"] == 1
    assert len(body["items"]) == 1
    assert body["items"][0]["title"] in {"First", "Second"}


@pytest.mark.asyncio
async def test_empty_message_and_chat_queries_are_rejected(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
) -> None:
    user = await make_user()
    created = await client.post(
        "/api/conversations",
        json={},
        headers=auth_headers(user),
    )
    conversation_id = created.json()["id"]

    empty_query = await client.post(
        "/api/chat/query",
        json={"query": "   "},
        headers=auth_headers(user),
    )
    empty_message = await client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "   "},
        headers=auth_headers(user),
    )

    assert empty_query.status_code in {400, 422}
    assert empty_message.status_code in {400, 422}


@pytest.mark.asyncio
async def test_chat_query_reports_provider_unavailable_without_leaking_details(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
    infra: _TestInfrastructure,
) -> None:
    from app import app
    from app.api.chat import get_chat_llm_provider
    from app.rag.llm_provider import LLMConfigurationError, LLMProvider, LLMResponse

    class FailingProvider(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "failing"

        @property
        def model_name(self) -> str:
            return "failing-model"

        async def generate(
            self,
            prompt: str,
            *,
            system_instruction: str | None = None,
        ) -> LLMResponse:
            raise LLMConfigurationError("GEMINI_API_KEY=super-secret")

    user = await make_user()
    seed_chunk(infra, owner_id=user.id, text="Revenue evidence for failure test.")
    app.dependency_overrides[get_chat_llm_provider] = lambda: FailingProvider()
    try:
        response = await client.post(
            "/api/chat/query",
            json={"query": "revenue"},
            headers=auth_headers(user),
        )
    finally:
        app.dependency_overrides.pop(get_chat_llm_provider, None)

    assert response.status_code == 503
    assert "super-secret" not in response.text
    assert "temporarily unavailable" in response.json()["detail"]
