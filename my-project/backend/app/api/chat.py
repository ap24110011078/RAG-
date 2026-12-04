"""Chat query endpoint and provider dependencies (T052).

The router stays thin: authentication, request validation, provider injection,
and response shaping live here; retrieval and grounded generation live in
``app.services.chat_service``.  Provider errors are mapped to a generic 503 so
configuration details and credentials never reach clients.
"""

# NOTE: PEP 563 string annotations are deliberately avoided for FastAPI
# dependency/parameter compatibility (see app/api/documents.py).

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_active_user
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.db.models import User
from app.db.session import get_db_session
from app.rag.embedding_provider import (
    EmbeddingProvider,
    EmbeddingProviderError,
    get_embedding_provider,
)
from app.rag.llm_provider import LLMProvider, LLMProviderError, get_llm_provider
from app.services.chat_service import ChatAnswer, ChatService

logger = get_logger(__name__)

router = APIRouter(tags=["chat"])


# ===========================================================================
# Provider dependencies (overridden with fakes in tests)
# ===========================================================================


def get_chat_embedding_provider() -> EmbeddingProvider:
    """Resolve the configured embedding provider for chat requests."""
    return get_embedding_provider()


def get_chat_llm_provider() -> LLMProvider:
    """Resolve the configured LLM provider for chat requests."""
    return get_llm_provider()


# ===========================================================================
# Schemas
# ===========================================================================


class CitationResponse(BaseModel):
    """One traceable source attached to an answer."""

    index: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str | None = None
    page_number: int | None = None
    section_id: uuid.UUID | None = None
    heading: str | None = None
    snippet: str = ""
    score: float | None = None
    sources: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalMetadataResponse(BaseModel):
    """Diagnostics for the retrieval/generation run."""

    top_k: int
    document_ids: list[str] = Field(default_factory=list)
    semantic_results: int = 0
    keyword_results: int = 0
    fused_results: int = 0
    evidence_count: int = 0
    evidence_truncated: bool = False
    retrieval_latency_ms: float | None = None
    total_latency_ms: float | None = None
    sources: dict[str, int] = Field(default_factory=dict)
    provider: str | None = None
    model: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class ChatQueryRequest(BaseModel):
    """Natural-language question, optionally scoped to owned documents."""

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Question to answer from the user's documents",
    )
    document_ids: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=100,
        description="Optional document UUIDs to scope retrieval",
    )


class ChatQueryResponse(BaseModel):
    """Grounded answer, citations, and retrieval diagnostics."""

    query: str
    standalone_query: str
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    retrieval: RetrievalMetadataResponse


# ===========================================================================
# Endpoint
# ===========================================================================


@router.post(
    "/chat/query",
    response_model=ChatQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a grounded question across the user's documents",
)
async def query_documents(
    payload: ChatQueryRequest,
    current_user: Annotated[User, Depends(get_current_active_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    embedding_provider: Annotated[
        EmbeddingProvider, Depends(get_chat_embedding_provider)
    ],
    llm_provider: Annotated[LLMProvider, Depends(get_chat_llm_provider)],
) -> ChatQueryResponse:
    """Retrieve evidence and generate a cited answer for the caller."""
    service = ChatService(
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
    )
    try:
        answer = await service.generate_answer(
            db,
            user_id=current_user.id,
            query=payload.query,
            document_ids=payload.document_ids,
        )
    except (LLMProviderError, EmbeddingProviderError) as exc:
        raise llm_unavailable_error(exc) from exc

    return _as_query_response(payload.query, answer)


def _as_query_response(query: str, answer: ChatAnswer) -> ChatQueryResponse:
    return ChatQueryResponse(
        query=query,
        standalone_query=answer.standalone_query,
        answer=answer.answer,
        citations=[
            CitationResponse(**citation.to_dict()) for citation in answer.citations
        ],
        retrieval=RetrievalMetadataResponse(**answer.retrieval),
    )


def llm_unavailable_error(exc: Exception) -> AppException:
    logger.warning(
        "chat_generation_unavailable",
        error_type=type(exc).__name__,
        error=str(exc),
    )
    return AppException(
        "Answer generation is temporarily unavailable. Please try again later.",
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        error_code="LLM_UNAVAILABLE",
    )


__all__ = [
    "ChatQueryRequest",
    "ChatQueryResponse",
    "CitationResponse",
    "RetrievalMetadataResponse",
    "get_chat_embedding_provider",
    "get_chat_llm_provider",
    "llm_unavailable_error",
    "router",
]
