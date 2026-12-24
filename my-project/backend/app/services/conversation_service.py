"""Conversation persistence, history, ownership and follow-up rewriting (T053).

Conversation rows and messages are owned by a user.  Every read/write in this
module verifies ownership through the same authorization helper used by the
HTTP dependencies, so a caller cannot read or append to another user's
conversation by supplying its UUID.

Follow-up rewriting is deterministic and provider-independent.  When the new
query depends on earlier context (for example "How did it change?"), the most
recent user question is retained as context and the pair is saved as the
standalone retrieval query.  The original user text is always stored verbatim.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import BadRequestError
from app.db.models import Conversation, Document, Message, MessageRole

DEFAULT_HISTORY_LIMIT = 100
MAX_TITLE_CHARS = 120
MAX_SCOPE_DOCUMENTS = 100

_FOLLOW_UP_RE = re.compile(
    r"\b(?:"
    r"it|its|it's|they|them|their|theirs|this|that|these|those|"
    r"he|she|him|her|his|hers|"
    r"former|latter|above|previous|same|"
    r"what about|how about|tell me more|explain more|how so"
    r")\b",
    re.IGNORECASE,
)


class ConversationService:
    """Domain service for conversations and message history."""

    async def create_conversation(
        self,
        db: AsyncSession,
        *,
        user_id: uuid.UUID,
        title: str | None = None,
        document_scope: Sequence[uuid.UUID | str] | None = None,
    ) -> Conversation:
        """Create and persist an empty conversation owned by ``user_id``.

        ``document_scope`` is optional. When supplied, entries must be owned,
        non-deleted documents; an empty/None scope preserves the existing
        behaviour of searching across all the user's documents.
        """
        cleaned_title = self._clean_title(title)
        scope = await self.validate_document_scope(db, user_id, document_scope)
        conversation = Conversation(
            user_id=user_id,
            title=cleaned_title,
            document_scope=[str(value) for value in scope],
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)
        return conversation

    async def set_document_scope(
        self,
        db: AsyncSession,
        *,
        conversation_id: uuid.UUID | str,
        user_id: uuid.UUID,
        document_scope: Sequence[uuid.UUID | str] | None,
    ) -> Conversation:
        """Replace a conversation's document scope; ``None``/empty clears it.

        Ownership is resolved through the same helper as the HTTP dependency,
        so another user's conversation cannot be modified by supplying its id.
        """
        conversation = await self.get_conversation(
            db, conversation_id=conversation_id, user_id=user_id
        )
        scope = await self.validate_document_scope(db, user_id, document_scope)
        conversation.document_scope = [str(value) for value in scope]
        conversation.updated_at = datetime.now(UTC)
        await db.commit()
        await db.refresh(conversation)
        return conversation

    async def validate_document_scope(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        document_ids: Sequence[uuid.UUID | str] | None,
    ) -> list[uuid.UUID]:
        """Validate scope IDs as owned, non-deleted documents.

        Raises:
            BadRequestError: Too many IDs, invalid UUIDs, or any ID that is
                missing, deleted, or owned by another user. A single generic
                error avoids disclosing which documents exist for other users.
        """
        if not document_ids:
            return []
        if len(document_ids) > MAX_SCOPE_DOCUMENTS:
            raise BadRequestError(
                f"At most {MAX_SCOPE_DOCUMENTS} documents can scope a conversation"
            )

        parsed: list[uuid.UUID] = []
        for value in document_ids:
            try:
                document_id = value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
            except (TypeError, ValueError) as exc:
                raise BadRequestError(f"Invalid document id: {value!r}") from exc
            if document_id not in parsed:
                parsed.append(document_id)

        result = await db.execute(
            select(Document.id).where(
                Document.id.in_(parsed),
                Document.owner_id == user_id,
                Document.deleted_at.is_(None),
            )
        )
        allowed = {row[0] for row in result.all()}
        if len(allowed) != len(parsed):
            raise BadRequestError(
                "One or more scoped documents are unavailable or not owned by you"
            )
        return parsed

    async def list_conversations(
        self,
        db: AsyncSession,
        *,
        user_id: uuid.UUID,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[Conversation], int]:
        """Return the user's conversations, most recently updated first."""
        if offset < 0:
            raise ValueError("offset must be non-negative")
        if limit <= 0:
            raise ValueError("limit must be positive")

        total = await db.scalar(
            select(func.count())
            .select_from(Conversation)
            .where(Conversation.user_id == user_id)
        )
        result = await db.execute(
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(
                Conversation.updated_at.desc(),
                Conversation.created_at.desc(),
                Conversation.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )
        return list(result.scalars().all()), int(total or 0)

    async def get_conversation(
        self,
        db: AsyncSession,
        *,
        conversation_id: uuid.UUID | str,
        user_id: uuid.UUID,
    ) -> Conversation:
        """Resolve a conversation and enforce ownership.

        Raises:
            ResourceNotFoundError: Missing conversation (404).
            AuthorizationError: Conversation owned by another user (403).
            ValidationError: Malformed UUID (422).
        """
        # Imported lazily to avoid a module cycle through core.exceptions ->
        # services.auth_service while services/__init__ is importing.
        from app.api.dependencies import get_conversation_for_user

        return await get_conversation_for_user(db, conversation_id, user_id)

    async def get_messages(
        self,
        db: AsyncSession,
        *,
        conversation_id: uuid.UUID | str,
        user_id: uuid.UUID,
        limit: int = DEFAULT_HISTORY_LIMIT,
    ) -> list[Message]:
        """Return conversation messages in chronological order."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        conversation = await self.get_conversation(
            db, conversation_id=conversation_id, user_id=user_id
        )
        result = await db.execute(
            select(Message)
            .where(Message.conversation_id == conversation.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        )
        return list(reversed(result.scalars().all()))

    async def append_message(
        self,
        db: AsyncSession,
        *,
        conversation_id: uuid.UUID | str,
        user_id: uuid.UUID,
        role: str | MessageRole,
        content: str,
        standalone_query: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Message:
        """Append one validated message to an owned conversation."""
        conversation = await self.get_conversation(
            db, conversation_id=conversation_id, user_id=user_id
        )
        return await self._insert_message(
            db,
            conversation=conversation,
            role=role,
            content=content,
            standalone_query=standalone_query,
            metadata=metadata,
        )

    async def record_exchange(
        self,
        db: AsyncSession,
        *,
        conversation_id: uuid.UUID | str,
        user_id: uuid.UUID,
        user_content: str,
        standalone_query: str,
        assistant_content: str,
        assistant_metadata: dict[str, Any] | None = None,
    ) -> tuple[Message, Message]:
        """Persist a user/assistant pair atomically and return both messages."""
        conversation = await self.get_conversation(
            db, conversation_id=conversation_id, user_id=user_id
        )
        now = datetime.now(UTC)
        user_message = Message(
            conversation_id=conversation.id,
            user_id=conversation.user_id,
            role=MessageRole.USER.value,
            content=_require_text(user_content, "Message content"),
            standalone_query=_require_text(
                standalone_query, "Standalone query"
            ),
            created_at=now,
            updated_at=now,
        )
        assistant_message = Message(
            conversation_id=conversation.id,
            user_id=conversation.user_id,
            role=MessageRole.ASSISTANT.value,
            content=_require_text(assistant_content, "Assistant content"),
            standalone_query=None,
            message_metadata=dict(assistant_metadata or {}),
            created_at=now + timedelta(microseconds=1),
            updated_at=now + timedelta(microseconds=1),
        )
        if not conversation.title:
            conversation.title = self.derive_title(user_content)
        conversation.updated_at = now

        db.add(user_message)
        db.add(assistant_message)
        await db.commit()
        await db.refresh(user_message)
        await db.refresh(assistant_message)
        return user_message, assistant_message

    def rewrite_standalone_query(
        self,
        query: str,
        history: Sequence[Message],
    ) -> str:
        """Rewrite a context-dependent follow-up into a standalone query.

        The most recent prior user message is used as context.  First turns,
        self-contained questions, and conversations with no prior user query
        are returned unchanged.
        """
        cleaned = _require_text(query, "Query")
        previous = self.last_user_query(history)
        if not previous:
            return cleaned
        if not _FOLLOW_UP_RE.search(cleaned):
            return cleaned
        if previous.strip().casefold() == cleaned.casefold():
            return cleaned
        return f"{previous.strip()} {cleaned}"

    @staticmethod
    def last_user_query(history: Sequence[Message]) -> str | None:
        """Return the most recent non-empty user message content."""
        for message in reversed(history):
            role = getattr(message, "role", None)
            role_value = role.value if isinstance(role, MessageRole) else role
            if role_value == MessageRole.USER.value:
                content = (getattr(message, "content", "") or "").strip()
                if content:
                    return content
        return None

    @staticmethod
    def derive_title(query: str, *, max_chars: int = MAX_TITLE_CHARS) -> str:
        """Create a short conversation title from its first question."""
        cleaned = " ".join((query or "").split())
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[: max_chars - 1].rstrip() + "…"

    async def _insert_message(
        self,
        db: AsyncSession,
        *,
        conversation: Conversation,
        role: str | MessageRole,
        content: str,
        standalone_query: str | None,
        metadata: dict[str, Any] | None,
    ) -> Message:
        role_value = role.value if isinstance(role, MessageRole) else str(role)
        if role_value not in {item.value for item in MessageRole}:
            raise BadRequestError(f"Unsupported message role: {role_value!r}")

        now = datetime.now(UTC)
        message = Message(
            conversation_id=conversation.id,
            user_id=conversation.user_id,
            role=role_value,
            content=_require_text(content, "Message content"),
            standalone_query=(
                _require_text(standalone_query, "Standalone query")
                if standalone_query is not None
                else None
            ),
            message_metadata=dict(metadata or {}),
            created_at=now,
            updated_at=now,
        )
        conversation.updated_at = now
        db.add(message)
        await db.commit()
        await db.refresh(message)
        return message

    @staticmethod
    def _clean_title(title: str | None) -> str | None:
        if title is None:
            return None
        cleaned = " ".join(title.split())
        if not cleaned:
            return None
        return cleaned[:512]


def _require_text(value: str, field_name: str) -> str:
    if not value or not value.strip():
        raise BadRequestError(f"{field_name} must not be empty")
    return value.strip()


conversation_service = ConversationService()

__all__ = [
    "DEFAULT_HISTORY_LIMIT",
    "MAX_TITLE_CHARS",
    "ConversationService",
    "conversation_service",
]
