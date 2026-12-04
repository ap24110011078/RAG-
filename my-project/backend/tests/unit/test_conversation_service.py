"""Conversation persistence, ownership and rewrite tests (T053)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.core.exceptions import (
    AuthorizationError,
    BadRequestError,
    ResourceNotFoundError,
)
from app.db.models import MessageRole
from app.services.conversation_service import ConversationService


@pytest.mark.asyncio
async def test_create_list_and_append_messages_in_order(
    db_session: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    other = await make_user("other@example.com")
    service = ConversationService()

    conversation = await service.create_conversation(
        db_session,
        user_id=user.id,
        title="  Quarterly   review  ",
    )
    await service.create_conversation(
        db_session,
        user_id=other.id,
        title="Foreign",
    )
    user_message = await service.append_message(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        role=MessageRole.USER,
        content="What was revenue?",
        standalone_query="What was revenue?",
    )
    assistant_message = await service.append_message(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        role=MessageRole.ASSISTANT,
        content="Revenue increased.",
        metadata={"citations": []},
    )

    conversations, total = await service.list_conversations(
        db_session, user_id=user.id
    )
    history = await service.get_messages(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
    )

    assert conversation.title == "Quarterly review"
    assert total == 1
    assert [item.id for item in conversations] == [conversation.id]
    assert [message.id for message in history] == [
        user_message.id,
        assistant_message.id,
    ]
    assert history[0].standalone_query == "What was revenue?"
    assert history[1].message_metadata == {"citations": []}


@pytest.mark.asyncio
async def test_record_exchange_sets_title_and_chronological_roles(
    db_session: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    service = ConversationService()
    conversation = await service.create_conversation(
        db_session, user_id=user.id
    )

    user_message, assistant_message = await service.record_exchange(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        user_content="Summarise the findings.",
        standalone_query="Summarise the findings.",
        assistant_content="The findings are positive [1].",
        assistant_metadata={"citations": [{"index": 1}]},
    )
    await db_session.refresh(conversation)

    assert conversation.title == "Summarise the findings."
    assert user_message.role == "user"
    assert assistant_message.role == "assistant"
    assert user_message.created_at <= assistant_message.created_at
    assert assistant_message.message_metadata == {"citations": [{"index": 1}]}


def test_rewrite_uses_previous_question_for_follow_ups() -> None:
    service = ConversationService()
    history = [
        _message("user", "What was revenue in Q4?"),
        _message("assistant", "Revenue increased by 10%."),
    ]

    rewritten = service.rewrite_standalone_query("How did it change?", history)

    assert rewritten == "What was revenue in Q4? How did it change?"


@pytest.mark.parametrize(
    "query",
    [
        "What were operating costs?",
        "Summarise the risks.",
        "Compare 2024 and 2025.",
        "Why did revenue fall?",
    ],
)
def test_rewrite_leaves_standalone_questions_unchanged(query: str) -> None:
    service = ConversationService()
    history = [_message("user", "What was revenue?")]

    assert service.rewrite_standalone_query(query, history) == query


def test_rewrite_without_history_returns_query() -> None:
    service = ConversationService()

    assert (
        service.rewrite_standalone_query("How did it change?", [])
        == "How did it change?"
    )


@pytest.mark.asyncio
async def test_foreign_conversation_is_rejected_for_reads_and_writes(
    db_session: Any,
    make_user: Any,
) -> None:
    owner = await make_user("owner@example.com")
    other = await make_user("other@example.com")
    service = ConversationService()
    conversation = await service.create_conversation(
        db_session, user_id=owner.id, title="Private"
    )

    with pytest.raises(AuthorizationError):
        await service.get_messages(
            db_session,
            conversation_id=conversation.id,
            user_id=other.id,
        )
    with pytest.raises(AuthorizationError):
        await service.append_message(
            db_session,
            conversation_id=conversation.id,
            user_id=other.id,
            role=MessageRole.USER,
            content="Intrusion",
        )


@pytest.mark.asyncio
async def test_missing_conversation_raises_not_found(db_session: Any, make_user: Any) -> None:
    user = await make_user()
    service = ConversationService()

    with pytest.raises(ResourceNotFoundError):
        await service.get_messages(
            db_session,
            conversation_id=uuid.uuid4(),
            user_id=user.id,
        )


@pytest.mark.asyncio
async def test_invalid_role_and_empty_content_are_rejected(
    db_session: Any,
    make_user: Any,
) -> None:
    user = await make_user()
    service = ConversationService()
    conversation = await service.create_conversation(
        db_session, user_id=user.id
    )

    with pytest.raises(BadRequestError):
        await service.append_message(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            role="invalid",
            content="Hello",
        )
    with pytest.raises(BadRequestError):
        await service.append_message(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            role=MessageRole.USER,
            content="   ",
        )


class _Message:
    def __init__(self, role: str, content: str) -> None:
        self.role = role
        self.content = content


def _message(role: str, content: str) -> _Message:
    return _Message(role, content)
