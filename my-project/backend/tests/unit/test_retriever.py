"""Unit tests for DocumentRetriever (T045).

Runs against a throwaway SQLite database (no PostgreSQL/pgvector required).
Vector search uses the Python fallback path exercised by
``DocumentRetriever(native_vector_search=False)`` together with injected
embeddings.  Keyword search uses the SQL LIKE fallback path.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from app.db.models import Document, DocumentChunk, DocumentStatus
from app.rag.embedding_provider import BaseEmbeddingProvider
from app.rag.retriever import DocumentRetriever, RetrievalFilters
from tests.conftest import TestInfrastructure


class FakeEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(self, query_vector: list[float]) -> None:
        super().__init__(model_name="test/fake", dimension=len(query_vector))
        self._query_vector = query_vector
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return list(self._query_vector)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * self.dimension for _ in texts]


def _seed_chunk(
    infra: TestInfrastructure,
    *,
    owner_id: uuid.UUID,
    text: str,
    embedding: list[float] | None,
    document_id: uuid.UUID | None = None,
    filename: str = "doc.pdf",
    heading: str | None = None,
    page_number: int | None = None,
    document_type: str = "pdf",
    metadata: dict[str, Any] | None = None,
    deleted: bool = False,
) -> tuple[Document, DocumentChunk]:
    session = infra.session_factory()
    try:
        doc = session.get(Document, document_id) if document_id else None
        if doc is None:
            doc = Document(
                owner_id=owner_id,
                filename=filename,
                content_hash=uuid.uuid4().hex,
                storage_path=f"documents/{owner_id}/{uuid.uuid4()}.pdf",
                mime_type="application/pdf",
                file_size_bytes=10,
                status=DocumentStatus.APPROVED,
                uploaded_at=datetime.now(UTC),
                deleted_at=datetime.now(UTC) if deleted else None,
            )
            session.add(doc)
            session.flush()

        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_text=text,
            chunk_order=0,
            page_number=page_number,
            heading=heading,
            filename=filename,
            document_type=document_type,
            chunk_metadata=metadata or {},
            embedding=embedding,
            embedding_model="test/fake" if embedding else None,
        )
        session.add(chunk)
        session.commit()
        session.refresh(chunk)
        session.refresh(doc)
        session.expunge(chunk)
        session.expunge(doc)
        return doc, chunk
    finally:
        session.close()


async def _retriever(
    db_session: Any,
    query_vector: list[float],
    *,
    candidate_limit: int = 50,
) -> DocumentRetriever:
    return DocumentRetriever(
        db_session,
        embedding_provider=FakeEmbeddingProvider(query_vector),
        candidate_limit=candidate_limit,
        native_vector_search=False,
    )


@pytest.mark.asyncio
async def test_semantic_retrieval_ranks_by_similarity_and_respects_top_k(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    doc1, _ = _seed_chunk(infra, owner_id=user.id, text="cat chunk", embedding=[1.0, 0.0, 0.0])
    _seed_chunk(infra, owner_id=user.id, text="dog chunk", embedding=[0.0, 1.0, 0.0])
    doc3, _ = _seed_chunk(infra, owner_id=user.id, text="close cat", embedding=[0.9, 0.1, 0.0])

    retriever = await _retriever(db_session, [1.0, 0.0, 0.0])
    results = await retriever.retrieve_semantic(
        "cats",
        filters=RetrievalFilters(user_id=user.id),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].score >= results[1].score
    assert results[0].chunk_text in {"cat chunk", "close cat"}
    assert {result.document_id for result in results} == {doc1.id, doc3.id}


@pytest.mark.asyncio
async def test_keyword_retrieval_returns_matches(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    _seed_chunk(
        infra,
        owner_id=user.id,
        text="revenue increased in Q4",
        embedding=[0.1, 0.2, 0.3],
    )
    _seed_chunk(
        infra,
        owner_id=user.id,
        text="risks include supply chain",
        embedding=[0.3, 0.2, 0.1],
    )

    retriever = await _retriever(db_session, [0.0, 0.0, 1.0])
    results = await retriever.retrieve_keyword(
        "revenue Q4",
        filters=RetrievalFilters(user_id=user.id),
        top_k=5,
    )

    assert len(results) == 1
    assert "revenue" in results[0].chunk_text.lower()


@pytest.mark.asyncio
async def test_metadata_filters_and_document_scoping(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    other_user = await make_user(email="other@example.com")

    doc_a, _ = _seed_chunk(
        infra,
        owner_id=user.id,
        text="policy alpha",
        embedding=[1.0, 0.0],
        filename="alpha.pdf",
        heading="Policy",
        page_number=1,
        document_type="pdf",
        metadata={"topic": "policy"},
    )
    _seed_chunk(
        infra,
        owner_id=user.id,
        text="policy beta",
        embedding=[0.9, 0.1],
        filename="beta.pdf",
        heading="Finance",
        page_number=2,
        document_type="pdf",
        metadata={"topic": "finance"},
    )
    _seed_chunk(
        infra,
        owner_id=other_user.id,
        text="policy other user",
        embedding=[1.0, 0.0],
        filename="alpha.pdf",
    )

    retriever = await _retriever(db_session, [1.0, 0.0])
    results = await retriever.retrieve_semantic(
        "policy",
        filters=RetrievalFilters(
            user_id=user.id,
            document_ids=[doc_a.id],
            filename="alpha.pdf",
            heading="Policy",
            page_number=1,
            document_type="pdf",
            metadata={"topic": "policy"},
        ),
        top_k=10,
    )

    assert len(results) == 1
    assert results[0].chunk_text == "policy alpha"


@pytest.mark.asyncio
async def test_empty_and_no_match_queries(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    _seed_chunk(infra, owner_id=user.id, text="hello world", embedding=[1.0, 0.0])

    retriever = await _retriever(db_session, [1.0, 0.0])
    with pytest.raises(ValueError, match="must not be empty"):
        await retriever.retrieve_semantic("   ", filters=RetrievalFilters(user_id=user.id))

    results = await retriever.retrieve_keyword(
        "nonexistentkeywordterm",
        filters=RetrievalFilters(user_id=user.id),
    )
    assert results == []


@pytest.mark.asyncio
async def test_deleted_documents_are_excluded(
    infra: TestInfrastructure,
    make_user: Any,
    db_session: Any,
) -> None:
    user = await make_user()
    _seed_chunk(
        infra,
        owner_id=user.id,
        text="deleted content",
        embedding=[1.0, 0.0],
        deleted=True,
    )

    retriever = await _retriever(db_session, [1.0, 0.0])
    results = await retriever.retrieve_semantic(
        "deleted",
        filters=RetrievalFilters(user_id=user.id),
    )
    assert results == []
