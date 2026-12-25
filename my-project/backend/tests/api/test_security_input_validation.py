"""Focused T074 regression tests for HTTP-level security and input validation.

Covers genuine gaps in the existing suite: real auth endpoint flows and token
validation, oversized/malformed request bodies, invalid path UUIDs, and upload
size enforcement.  Uses the real FastAPI app with the hermetic doubles from
``tests/conftest.py``; no external infrastructure is required.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from jose import jwt
from sqlalchemy import update

from app.core.config import settings
from app.core.security import create_access_token
from app.db.models import User

VALID_PASSWORD = "correct-horse-battery-staple"


@pytest.mark.asyncio
async def test_register_validates_email_and_password_and_hides_hash(
    client: AsyncClient,
) -> None:
    weak = await client.post(
        "/api/auth/register",
        json={"email": "weak@example.com", "password": "short"},
    )
    assert weak.status_code == 422

    overlong = await client.post(
        "/api/auth/register",
        json={"email": "long@example.com", "password": "a" * 129},
    )
    assert overlong.status_code == 422

    bad_email = await client.post(
        "/api/auth/register",
        json={"email": "not-an-email", "password": VALID_PASSWORD},
    )
    assert bad_email.status_code == 422

    created = await client.post(
        "/api/auth/register",
        json={"email": "New.User@Example.com", "password": VALID_PASSWORD},
    )
    assert created.status_code == 201
    body = created.json()
    assert body["email"] == "new.user@example.com"
    assert body["is_active"] is True
    assert "password" not in body and "password_hash" not in body

    duplicate = await client.post(
        "/api/auth/register",
        json={"email": "new.user@example.com", "password": VALID_PASSWORD},
    )
    assert duplicate.status_code == 409


@pytest.mark.asyncio
async def test_login_and_me_validate_credentials_and_tokens(
    client: AsyncClient,
) -> None:
    created = await client.post(
        "/api/auth/register",
        json={"email": "login@example.com", "password": VALID_PASSWORD},
    )
    assert created.status_code == 201

    wrong_password = await client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "wrong-password"},
    )
    assert wrong_password.status_code == 401
    assert "wrong-password" not in wrong_password.text

    overlong = await client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "a" * 129},
    )
    assert overlong.status_code == 422

    unknown_email = await client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": VALID_PASSWORD},
    )
    assert unknown_email.status_code == 401
    assert unknown_email.json()["detail"] == wrong_password.json()["detail"]

    login = await client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": VALID_PASSWORD},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    assert login.json()["token_type"] == "bearer"

    me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["id"] == created.json()["id"]
    assert me.json()["email"] == "login@example.com"
    assert "password_hash" not in me.json()

    assert (await client.get("/api/auth/me")).status_code == 401
    assert (
        await client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    ).status_code == 401
    past = datetime.now(UTC) - timedelta(seconds=10)
    expired = jwt.encode(
        {"sub": created.json()["id"], "exp": past},
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    assert (
        await client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired}"})
    ).status_code == 401
    deleted_subject = create_access_token(str(uuid.uuid4()))
    assert (
        await client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {deleted_subject}"},
        )
    ).status_code == 401


@pytest.mark.asyncio
async def test_inactive_user_cannot_authenticate_or_use_token(
    client: AsyncClient,
    infra: Any,
) -> None:
    created = await client.post(
        "/api/auth/register",
        json={"email": "inactive@example.com", "password": VALID_PASSWORD},
    )
    assert created.status_code == 201
    token = (
        await client.post(
            "/api/auth/login",
            json={"email": "inactive@example.com", "password": VALID_PASSWORD},
        )
    ).json()["access_token"]

    with infra.session_factory() as session:
        session.execute(
            update(User).where(User.email == "inactive@example.com").values(is_active=False)
        )
        session.commit()

    inactive_login = await client.post(
        "/api/auth/login",
        json={"email": "inactive@example.com", "password": VALID_PASSWORD},
    )
    assert inactive_login.status_code == 403
    assert inactive_login.json()["detail"] == "User account is inactive"

    headers = {"Authorization": f"Bearer {token}"}
    assert (await client.get("/api/auth/me", headers=headers)).status_code == 403
    assert (await client.get("/api/documents", headers=headers)).status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("POST", "/api/chat/query", {"json": {"query": "x" * 2001}}),
        ("POST", "/api/chat/query", {"json": {"query": "   "}}),
        (
            "POST",
            "/api/chat/query",
            {"json": {"query": "hello", "document_ids": [str(uuid.uuid4())] * 101}},
        ),
        ("POST", "/api/conversations", {"json": {"title": "t" * 513}}),
        (
            "POST",
            "/api/conversations",
            {"json": {"document_scope": [str(uuid.uuid4())] * 101}},
        ),
        ("PATCH", "/api/conversations/not-a-uuid", {"json": {"document_scope": None}}),
        ("POST", "/api/conversations/not-a-uuid/messages", {"json": {"content": "hi"}}),
        ("GET", "/api/conversations/not-a-uuid/messages", {}),
        ("GET", "/api/documents/not-a-uuid", {}),
        ("GET", "/api/documents/not-a-uuid/status", {}),
        ("DELETE", "/api/documents/not-a-uuid", {}),
        ("POST", "/api/documents/not-a-uuid/retry", {}),
    ],
)
async def test_oversized_inputs_and_invalid_uuid_paths_are_rejected(
    method: str,
    path: str,
    kwargs: dict[str, Any],
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
) -> None:
    user = await make_user()
    response = await client.request(method, path, headers=auth_headers(user), **kwargs)
    assert response.status_code in (400, 422)


@pytest.mark.asyncio
async def test_conversation_message_content_and_limit_bounds(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
) -> None:
    user = await make_user()
    headers = auth_headers(user)
    created = await client.post("/api/conversations", json={}, headers=headers)
    conversation_id = created.json()["id"]
    messages_path = f"/api/conversations/{conversation_id}/messages"

    too_long = await client.post(
        messages_path,
        json={"content": "a" * 2001},
        headers=headers,
    )
    assert too_long.status_code == 422

    oversized_scope = await client.post(
        messages_path,
        json={"content": "What happened?", "document_ids": [str(uuid.uuid4())] * 101},
        headers=headers,
    )
    assert oversized_scope.status_code == 422

    over_limit = await client.get(
        messages_path,
        params={"limit": 201},
        headers=headers,
    )
    assert over_limit.status_code == 422


@pytest.mark.asyncio
async def test_upload_rejects_oversized_file_without_leaking_paths(
    client: AsyncClient,
    make_user: Any,
    auth_headers: Any,
) -> None:
    user = await make_user()
    oversized = b"%PDF-1.4\n" + (b" " * (25 * 1024 * 1024))
    response = await client.post(
        "/api/documents/upload",
        files={"file": ("oversized.pdf", oversized, "application/pdf")},
        headers=auth_headers(user),
    )

    assert response.status_code == 400
    assert "25 MB" in response.text
    assert "storage" not in response.text.lower()
