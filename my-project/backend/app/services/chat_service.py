"""Grounded answer generation pipeline (T054/T055).

Flow: rewrite/accept standalone query -> hybrid retrieval -> reciprocal rank
fusion -> evidence/citation construction -> grounded prompt -> LLM provider.
No LLM call is made when retrieval returns no evidence; the exact fallback
answer is returned with an empty citation list instead.

The service depends on provider *interfaces*, so the HTTP route can inject the
configured Gemini provider and the test suite can inject deterministic fakes.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import get_logger
from app.core.metrics import observe_retrieval_latency
from app.db.models import Message
from app.rag.citation_builder import Citation, citations_as_dicts
from app.rag.embedding_provider import EmbeddingProvider, get_embedding_provider
from app.rag.hybrid_ranker import HybridRanker
from app.rag.llm_provider import LLMProvider, get_llm_provider
from app.rag.prompt_builder import (
    NO_EVIDENCE_ANSWER,
    PromptBuilder,
)
from app.rag.retriever import DocumentRetriever, RetrievalFilters

logger = get_logger(__name__)

DEFAULT_TOP_K = 5
MIN_CANDIDATE_LIMIT = 50


@dataclass(frozen=True, slots=True)
class ChatAnswer:
    """Result of one grounded answer generation."""

    answer: str
    standalone_query: str
    citations: tuple[Citation, ...] = ()
    retrieval: dict[str, Any] = field(default_factory=dict)

    @property
    def message_metadata(self) -> dict[str, Any]:
        """Metadata persisted with the assistant message."""
        return {
            "citations": citations_as_dicts(self.citations),
            "retrieval": dict(self.retrieval),
            "standalone_query": self.standalone_query,
        }


class ChatService:
    """Orchestrate retrieval, grounding, and answer generation."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        llm_provider: LLMProvider | None = None,
        top_k: int | None = None,
        max_citations: int | None = None,
        max_evidence_chars: int | None = None,
        retriever: DocumentRetriever | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._llm_provider = llm_provider
        self.top_k = top_k if top_k is not None else settings.chat_top_k
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        citations_limit = (
            max_citations
            if max_citations is not None
            else settings.chat_max_citations
        )
        evidence_limit = (
            max_evidence_chars
            if max_evidence_chars is not None
            else settings.chat_max_evidence_chars
        )
        self.prompt_builder = prompt_builder or PromptBuilder(
            max_evidence_chars=evidence_limit,
            max_citations=citations_limit,
        )
        self._retriever = retriever

    async def generate_answer(
        self,
        db: AsyncSession,
        *,
        user_id: uuid.UUID,
        query: str,
        standalone_query: str | None = None,
        document_ids: Sequence[uuid.UUID | str] | None = None,
    ) -> ChatAnswer:
        """Answer ``query`` using only retrieved evidence owned by ``user_id``.

        ``document_ids`` optionally narrows retrieval to a set of documents.
        Ownership is always enforced by the retriever's join against
        ``Document.owner_id``, even when the caller supplies arbitrary IDs.
        """
        from app.core.dependencies import validate_search_query

        cleaned_query = validate_search_query(query)
        cleaned_standalone = validate_search_query(
            standalone_query or cleaned_query
        )
        started = time.perf_counter()

        scope: list[uuid.UUID | str] | None = (
            list(document_ids) if document_ids else None
        )
        retriever = self._retriever or DocumentRetriever(
            db,
            embedding_provider=self._resolve_embedding_provider(),
            candidate_limit=max(MIN_CANDIDATE_LIMIT, self.top_k * 10),
        )
        filters = RetrievalFilters(user_id=user_id, document_ids=scope)
        semantic, keyword = await retriever.retrieve_all(
            cleaned_standalone,
            filters=filters,
            top_k=self.top_k,
        )
        ranked = HybridRanker().fuse(semantic=semantic, keyword=keyword)
        prompt = self.prompt_builder.build(cleaned_standalone, ranked)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        try:
            observe_retrieval_latency("chat_retrieval", (time.perf_counter() - started))
        except Exception:
            pass

        retrieval_metadata: dict[str, Any] = {
            "top_k": self.top_k,
            "document_ids": [str(value) for value in (scope or [])],
            "semantic_results": len(semantic),
            "keyword_results": len(keyword),
            "fused_results": len(ranked),
            "evidence_count": len(prompt.citations),
            "evidence_truncated": prompt.truncated,
            "retrieval_latency_ms": latency_ms,
            "sources": _source_counts(ranked),
        }

        if not prompt.has_evidence:
            retrieval_metadata["reason"] = "no_evidence"
            logger.info(
                "chat_answer_without_evidence",
                user_id=str(user_id),
                standalone_query=cleaned_standalone,
            )
            return ChatAnswer(
                answer=NO_EVIDENCE_ANSWER,
                standalone_query=cleaned_standalone,
                citations=(),
                retrieval=retrieval_metadata,
            )

        provider = self._resolve_llm_provider()
        response = await provider.generate(
            prompt.user_prompt,
            system_instruction=prompt.system_prompt,
        )
        answer = response.text.strip()
        citations: tuple[Citation, ...] = prompt.citations
        if answer == NO_EVIDENCE_ANSWER:
            # Do not attach citations to an answer that explicitly says the
            # evidence was insufficient.
            citations = ()
            retrieval_metadata["reason"] = "insufficient_evidence"

        retrieval_metadata.update(
            {
                "provider": response.provider,
                "model": response.model,
                "finish_reason": response.finish_reason,
                "usage": dict(response.usage),
            }
        )
        retrieval_metadata["total_latency_ms"] = round(
            (time.perf_counter() - started) * 1000, 2
        )
        logger.info(
            "chat_answer_generated",
            user_id=str(user_id),
            evidence_count=len(prompt.citations),
            provider=response.provider,
        )
        return ChatAnswer(
            answer=answer,
            standalone_query=cleaned_standalone,
            citations=citations,
            retrieval=retrieval_metadata,
        )

    async def answer_conversation_message(
        self,
        db: AsyncSession,
        *,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        content: str,
        history: Sequence[Message],
        document_ids: Sequence[uuid.UUID | str] | None = None,
    ) -> ChatAnswer:
        """Rewrite a conversation follow-up and generate its grounded answer.

        ``document_ids`` is the effective scope (conversation scope, optionally
        narrowed by the message). Ownership and deletion are enforced again by
        the retriever, so an invalid scope simply yields no evidence.
        """
        from app.services.conversation_service import conversation_service

        standalone = conversation_service.rewrite_standalone_query(content, history)
        return await self.generate_answer(
            db,
            user_id=user_id,
            query=content,
            standalone_query=standalone,
            document_ids=document_ids,
        )

    def _resolve_embedding_provider(self) -> EmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider()
        return self._embedding_provider

    def _resolve_llm_provider(self) -> LLMProvider:
        if self._llm_provider is None:
            self._llm_provider = get_llm_provider()
        return self._llm_provider


def _source_counts(ranked: Sequence[Any]) -> dict[str, int]:
    counts = {"semantic": 0, "keyword": 0, "both": 0}
    for item in ranked:
        sources = tuple(getattr(item, "sources", ()))
        if "semantic" in sources and "keyword" in sources:
            counts["both"] += 1
        elif "semantic" in sources:
            counts["semantic"] += 1
        elif "keyword" in sources:
            counts["keyword"] += 1
    return counts


chat_service = ChatService()

__all__ = ["ChatAnswer", "ChatService", "chat_service"]
