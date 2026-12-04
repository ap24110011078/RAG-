"""Unit tests for document and conversation authorization rules (T059)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from app.api.dependencies import (
    get_conversation_for_user,
    get_document_for_user,
    validate_uuid,
    verify_resource_ownership,
)
from app.core.exceptions import (
    AuthorizationError,
    ResourceNotFoundError,
    ValidationError,
)
from app.db.models import Conversation, DocumentStatus
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.helpers import persist_document


@pytest.mark.asyncio
async def test_document_access_allows_owner_only(
    db_session: Any,
    make_user: Any,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    document = persist_document(infra, owner.id)

    resolved = await get_document_for_user(db_session, document.id, owner.id)

    assert resolved.id == document.id
    with pytest.raises(AuthorizationError):
        await get_document_for_user(db_session, document.id, other.id)


@pytest.mark.asyncio
async def test_missing_and_deleted_documents_are_not_found(
    db_session: Any,
    make_user: Any,
    infra: _TestInfrastructure,
) -> None:
    owner = await make_user()
    deleted = persist_document(
        infra,
        owner.id,
        deleted_at=datetime.now(UTC),
        status=DocumentStatus.APPROVED,
    )

    with pytest.raises(ResourceNotFoundError):
        await get_document_for_user(db_session, uuid.uuid4(), owner.id)
    with pytest.raises(ResourceNotFoundError):
        await get_document_for_user(db_session, deleted.id, owner.id)

    allowed = await get_document_for_user(
        db_session,
        deleted.id,
        owner.id,
        include_deleted=True,
    )
    assert allowed.id == deleted.id


@pytest.mark.asyncio
async def test_conversation_access_allows_owner_only(
    db_session: Any,
    make_user: Any,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    conversation = Conversation(user_id=owner.id, title="Private")
    db_session.add(conversation)
    await db_session.commit()
    await db_session.refresh(conversation)

    resolved = await get_conversation_for_user(
        db_session, conversation.id, owner.id
    )

    assert resolved.id == conversation.id
    with pytest.raises(AuthorizationError):
        await get_conversation_for_user(db_session, conversation.id, other.id)


@pytest.mark.asyncio
async def test_missing_conversation_is_not_found(
    db_session: Any,
    make_user: Any,
) -> None:
    user = await make_user()

    with pytest.raises(ResourceNotFoundError):
        await get_conversation_for_user(db_session, uuid.uuid4(), user.id)


def test_verify_resource_ownership_distinguishes_missing_and_foreign() -> None:
    user_id = uuid.uuid4()
    foreign = SimpleNamespace(owner_id=uuid.uuid4())
    owned = SimpleNamespace(owner_id=user_id)

    with pytest.raises(ResourceNotFoundError):
        verify_resource_ownership(None, user_id)
    with pytest.raises(AuthorizationError):
        verify_resource_ownership(foreign, user_id)
    verify_resource_ownership(owned, user_id)
    verify_resource_ownership(SimpleNamespace(owner_id=None), user_id)


def test_validate_uuid_accepts_uuid_and_rejects_malformed_values() -> None:
    value = uuid.uuid4()

    assert validate_uuid(value) == value
    assert validate_uuid(str(value)) == value
    with pytest.raises(ValidationError):
        validate_uuid("not-a-uuid", field_name="document_id")
