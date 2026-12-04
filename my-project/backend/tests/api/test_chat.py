"""API contract tests for chat query/answer flows (T047).

These tests run against the real FastAPI routes and pipeline delivered by
T050–T055.  Provider dependencies are replaced by deterministic fakes in
``tests/conftest.py``; SQL and routing are real.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from httpx import AsyncClient

from app import app

CHAT_QUERY_PATH = "/api/chat/query"
CONVERSATION_MESSAGE_PATH_TEMPLATE = "/api/conversations/{conversation_id}/messages"


def _require_route(method: str, path: str) -> None:
    """Fail if the production route is missing from the OpenAPI schema."""
    paths = app.openapi().get("paths", {})
    operations = paths.get(path, {})
    assert method.lower() in operations, f"{method} {path} is not registered"


def _query_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query": "What does the report say about revenue?",
        "document_ids": [],
    }
    payload.update(overrides)
    return payload


@pytest.mark.asyncio
async def test_chat_query_returns_answer_with_citations(
    client: AsyncClient,
    auth_headers: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    _require_route("POST", CHAT_QUERY_PATH)

    response = await client.post(
        CHAT_QUERY_PATH,
        json=_query_payload(),
        headers=auth_headers(user),
    )

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body.get("answer"), str) and body["answer"].strip()
    assert "citations" in body
    assert isinstance(body["citations"], list)


@pytest.mark.asyncio
async def test_chat_query_requires_authentication(client: AsyncClient) -> None:
    _require_route("POST", CHAT_QUERY_PATH)

    response = await client.post(CHAT_QUERY_PATH, json=_query_payload())

    assert response.status_code in {401, 403}


@pytest.mark.asyncio
async def test_chat_query_rejects_empty_query(
    client: AsyncClient,
    auth_headers: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    _require_route("POST", CHAT_QUERY_PATH)

    response = await client.post(
        CHAT_QUERY_PATH,
        json=_query_payload(query="   "),
        headers=auth_headers(user),
    )

    assert response.status_code in {400, 422}


@pytest.mark.asyncio
async def test_chat_query_can_be_scoped_to_documents(
    client: AsyncClient,
    auth_headers: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    _require_route("POST", CHAT_QUERY_PATH)

    document_id = str(uuid.uuid4())
    response = await client.post(
        CHAT_QUERY_PATH,
        json=_query_payload(document_ids=[document_id]),
        headers=auth_headers(user),
    )

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body.get("answer"), str)
    assert "citations" in body


@pytest.mark.asyncio
async def test_chat_query_reports_missing_evidence_without_fabricating(
    client: AsyncClient,
    auth_headers: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    _require_route("POST", CHAT_QUERY_PATH)

    response = await client.post(
        CHAT_QUERY_PATH,
        json=_query_payload(query="unanswerable topic with no documents"),
        headers=auth_headers(user),
    )

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body.get("answer"), str) and body["answer"].strip()
    assert body.get("citations") == []


@pytest.mark.asyncio
async def test_conversation_message_flow_returns_answer(
    client: AsyncClient,
    auth_headers: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    _require_route("POST", CONVERSATION_MESSAGE_PATH_TEMPLATE)

    created = await client.post(
        "/api/conversations",
        json={"title": "Findings"},
        headers=auth_headers(user),
    )
    assert created.status_code == 201
    conversation_id = created.json()["id"]

    response = await client.post(
        CONVERSATION_MESSAGE_PATH_TEMPLATE.format(conversation_id=conversation_id),
        json={"content": "Summarise the key findings."},
        headers=auth_headers(user),
    )

    assert response.status_code in {200, 201}
    body = response.json()
    assert isinstance(body.get("answer"), str) or isinstance(body.get("content"), str)
