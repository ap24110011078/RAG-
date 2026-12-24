"""Conversation and message endpoints (T052/T053).

All routes require an active authenticated user.  Conversation ownership is
resolved by the shared ``get_owned_conversation`` dependency: foreign
conversations yield 403 and missing/deleted ones 404.  The router delegates
history and persistence to ``conversation_service`` and answer generation to
``chat_service``.
"""

# PEP 563 annotations are avoided for FastAPI parameter compatibility.

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.chat import (
    CitationResponse,
    RetrievalMetadataResponse,
    get_chat_embedding_provider,
    get_chat_llm_provider,
    llm_unavailable_error,
)
from app.api.dependencies import (
    PaginationParams,
    get_current_active_user,
    get_owned_conversation,
    get_pagination,
)
from app.core.config import settings
from app.db.models import Conversation, Message, User
from app.db.session import get_db_session
from app.rag.embedding_provider import EmbeddingProvider, EmbeddingProviderError
from app.rag.llm_provider import LLMProvider, LLMProviderError
from app.services.chat_service import ChatAnswer, ChatService
from app.services.conversation_service import conversation_service

router = APIRouter(prefix="/conversations", tags=["conversations"])


# ===========================================================================
# Schemas
# ===========================================================================


class CreateConversationRequest(BaseModel):
    """Optional title and document scope for a new conversation."""

    title: str | None = Field(default=None, max_length=512)
    document_scope: list[uuid.UUID] | None = Field(
        default=None,
        max_length=100,
        description="Optional owned document UUIDs to scope retrieval",
    )


class UpdateConversationScopeRequest(BaseModel):
    """Replace a conversation's document scope; ``null`` clears it."""

    document_scope: list[uuid.UUID] | None = Field(
        default=None,
        max_length=100,
        description="Owned document UUIDs, or null to search all documents",
    )


class ConversationResponse(BaseModel):
    """Conversation metadata shown in the history/list UI."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str | None = None
    document_scope: list[uuid.UUID] | None = None
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated, owner-scoped conversation collection."""

    items: list[ConversationResponse]
    total: int
    page: int
    page_size: int


class MessageResponse(BaseModel):
    """A persisted message with citations decoded from its metadata."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str
    content: str
    standalone_query: str | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class MessageListResponse(BaseModel):
    """Chronological conversation history."""

    items: list[MessageResponse]
    total: int


class ConversationMessageRequest(BaseModel):
    """A new user message in an existing conversation.

    ``document_ids`` carries the conversation's active scope from the UI. When
    empty, the conversation's persisted ``document_scope`` is used instead, so
    older clients keep their previous unscoped behaviour.
    """

    content: str = Field(min_length=1, max_length=2000)
    document_ids: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=100,
        description="Optional owned document UUIDs to scope this message",
    )


class ConversationMessageResponse(BaseModel):
    """Generated answer plus the persisted user/assistant turn."""

    conversation_id: uuid.UUID
    answer: str
    content: str
    standalone_query: str
    citations: list[CitationResponse] = Field(default_factory=list)
    retrieval: RetrievalMetadataResponse
    user_message: MessageResponse
    assistant_message: MessageResponse


# ===========================================================================
# Endpoints
# ===========================================================================


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation",
)
async def create_conversation(
    payload: CreateConversationRequest,
    current_user: Annotated[User, Depends(get_current_active_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationResponse:
    """Create an empty conversation owned by the authenticated user."""
    conversation = await conversation_service.create_conversation(
        db,
        user_id=current_user.id,
        title=payload.title,
        document_scope=payload.document_scope,
    )
    return ConversationResponse.model_validate(conversation)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
    status_code=status.HTTP_200_OK,
    summary="Replace a conversation's document scope",
)
async def update_conversation_scope(
    payload: UpdateConversationScopeRequest,
    conversation: Annotated[Conversation, Depends(get_owned_conversation)],
    current_user: Annotated[User, Depends(get_current_active_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationResponse:
    """Set or clear the documents that scope retrieval for a conversation.

    Scope IDs are validated as owned, non-deleted documents. Invalid, deleted
    or foreign IDs are rejected with a generic 400 so the API never discloses
    whether another user's document exists.
    """
    updated = await conversation_service.set_document_scope(
        db,
        conversation_id=conversation.id,
        user_id=current_user.id,
        document_scope=payload.document_scope,
    )
    return ConversationResponse.model_validate(updated)


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List the authenticated user's conversations",
)
async def list_conversations(
    current_user: Annotated[User, Depends(get_current_active_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    pagination: Annotated[PaginationParams, Depends(get_pagination)],
) -> ConversationListResponse:
    """Return owned conversations, most recently updated first."""
    conversations, total = await conversation_service.list_conversations(
        db,
        user_id=current_user.id,
        offset=pagination.offset,
        limit=pagination.limit,
    )
    return ConversationListResponse(
        items=[
            ConversationResponse.model_validate(conversation)
            for conversation in conversations
        ],
        total=total,
        page=pagination.page,
        page_size=pagination.page_size,
    )


@router.get(
    "/{conversation_id}/messages",
    response_model=MessageListResponse,
    summary="Get conversation history",
)
async def list_messages(
    conversation: Annotated[Conversation, Depends(get_owned_conversation)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = settings.conversation_history_limit,
) -> MessageListResponse:
    """Return the conversation's messages in chronological order."""
    messages = await conversation_service.get_messages(
        db,
        conversation_id=conversation.id,
        user_id=conversation.user_id,
        limit=limit,
    )
    return MessageListResponse(
        items=[_message_response(message) for message in messages],
        total=len(messages),
    )


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationMessageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ask a follow-up question in a conversation",
)
async def add_message(
    payload: ConversationMessageRequest,
    conversation: Annotated[Conversation, Depends(get_owned_conversation)],
    current_user: Annotated[User, Depends(get_current_active_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    embedding_provider: Annotated[
        EmbeddingProvider, Depends(get_chat_embedding_provider)
    ],
    llm_provider: Annotated[LLMProvider, Depends(get_chat_llm_provider)],
) -> ConversationMessageResponse:
    """Rewrite the follow-up, answer from evidence, and persist both turns."""
    history = await conversation_service.get_messages(
        db,
        conversation_id=conversation.id,
        user_id=current_user.id,
        limit=settings.conversation_history_limit,
    )
    # The UI sends the active scope on every message. Fall back to the
    # persisted conversation scope for older clients that omit it. Retrieval
    # still enforces ownership/deletion, so unknown IDs simply yield no
    # evidence and can never expose another user's document.
    effective_scope: list[uuid.UUID] | None = (
        list(payload.document_ids) if payload.document_ids else None
    )
    if effective_scope is None:
        try:
            effective_scope = [
                value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
                for value in (conversation.document_scope or [])
            ] or None
        except (TypeError, ValueError):
            # A legacy/corrupt scope must never block a conversation; fall
            # back to unscoped retrieval (still owner-filtered).
            effective_scope = None

    service = ChatService(
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
    )
    try:
        answer = await service.answer_conversation_message(
            db,
            user_id=current_user.id,
            conversation_id=conversation.id,
            content=payload.content,
            history=history,
            document_ids=effective_scope,
        )
    except (LLMProviderError, EmbeddingProviderError) as exc:
        raise llm_unavailable_error(exc) from exc

    user_message, assistant_message = await conversation_service.record_exchange(
        db,
        conversation_id=conversation.id,
        user_id=current_user.id,
        user_content=payload.content,
        standalone_query=answer.standalone_query,
        assistant_content=answer.answer,
        assistant_metadata=answer.message_metadata,
    )
    return _as_message_response(
        conversation.id,
        payload.content,
        answer,
        user_message,
        assistant_message,
    )


# ===========================================================================
# Shaping helpers
# ===========================================================================


def _message_response(message: Message) -> MessageResponse:
    metadata = dict(message.message_metadata or {})
    citations: list[CitationResponse] = []
    for raw in metadata.get("citations", []) or []:
        if isinstance(raw, dict):
            try:
                citations.append(CitationResponse(**raw))
            except (TypeError, ValueError):
                continue
    retrieval = metadata.get("retrieval")
    return MessageResponse(
        id=message.id,
        conversation_id=message.conversation_id,
        role=str(message.role),
        content=message.content,
        standalone_query=message.standalone_query,
        citations=citations,
        retrieval=dict(retrieval) if isinstance(retrieval, dict) else {},
        created_at=message.created_at,
    )


def _as_message_response(
    conversation_id: uuid.UUID,
    content: str,
    answer: ChatAnswer,
    user_message: Message,
    assistant_message: Message,
) -> ConversationMessageResponse:
    return ConversationMessageResponse(
        conversation_id=conversation_id,
        answer=answer.answer,
        content=answer.answer,
        standalone_query=answer.standalone_query,
        citations=[
            CitationResponse(**citation.to_dict()) for citation in answer.citations
        ],
        retrieval=RetrievalMetadataResponse(**answer.retrieval),
        user_message=_message_response(user_message),
        assistant_message=_message_response(assistant_message),
    )


__all__ = [
    "ConversationListResponse",
    "ConversationMessageRequest",
    "ConversationMessageResponse",
    "ConversationResponse",
    "CreateConversationRequest",
    "MessageListResponse",
    "MessageResponse",
    "UpdateConversationScopeRequest",
    "router",
]
