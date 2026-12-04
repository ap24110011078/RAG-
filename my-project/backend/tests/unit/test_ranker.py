"""Unit tests for Reciprocal Rank Fusion (T046)."""

from __future__ import annotations

import uuid

import pytest

from app.rag.hybrid_ranker import HybridRanker, RankerConfig
from app.rag.retriever import RetrievedChunk


def _chunk(
    name: str,
    *,
    document_id: uuid.UUID | None = None,
    score: float = 1.0,
    source: str = "semantic",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, name),
        document_id=document_id or uuid.uuid5(uuid.NAMESPACE_URL, name),
        chunk_text=name,
        score=score,
        source=source,
        metadata={"name": name},
    )


def test_empty_lists_produce_empty_ranking() -> None:
    ranker = HybridRanker()

    assert ranker.fuse() == []
    assert ranker.fuse([], []) == []
    assert ranker.fuse_documents([], []) == []


def test_one_retriever_only_produces_rrf_scores() -> None:
    first = _chunk("first", score=0.9)
    second = _chunk("second", score=0.5)
    ranker = HybridRanker(RankerConfig(k=10))

    ranked = ranker.fuse(semantic=[first, second])

    assert [item.chunk_id for item in ranked] == [first.chunk_id, second.chunk_id]
    assert ranked[0].score == pytest.approx(1 / (10 + 1))
    assert ranked[1].score == pytest.approx(1 / (10 + 2))
    assert ranked[0].sources == ("semantic",)
    assert ranked[0].ranks == {"semantic": 1}
    assert ranked[0].raw_scores == {"semantic": 0.9}


def test_overlapping_chunks_accumulate_contributions() -> None:
    shared = _chunk("shared")
    semantic_only = _chunk("semantic-only")
    keyword_only = _chunk("keyword-only", source="keyword")
    ranker = HybridRanker(RankerConfig(k=1))

    ranked = ranker.fuse(
        semantic=[semantic_only, shared],
        keyword=[shared, keyword_only],
    )

    scores = {item.chunk.chunk_text: item.score for item in ranked}
    assert scores["shared"] == pytest.approx(1 / (1 + 2) + 1 / (1 + 1))
    assert scores["semantic-only"] == pytest.approx(1 / (1 + 1))
    assert scores["keyword-only"] == pytest.approx(1 / (1 + 2))
    assert scores["shared"] > scores["semantic-only"]
    assert ranked[0].chunk.chunk_text == "shared"

    shared_result = next(item for item in ranked if item.chunk.chunk_text == "shared")
    assert shared_result.ranks == {"semantic": 2, "keyword": 1}
    assert shared_result.sources == ("semantic", "keyword")


def test_duplicate_chunk_in_one_list_counts_once() -> None:
    duplicate = _chunk("duplicate")
    ranker = HybridRanker(RankerConfig(k=0))

    ranked = ranker.fuse(semantic=[duplicate, duplicate, duplicate])

    assert len(ranked) == 1
    assert ranked[0].ranks == {"semantic": 1}
    assert ranked[0].score == pytest.approx(1.0)


def test_weights_and_k_are_configurable() -> None:
    chunk = _chunk("weighted")
    ranker = HybridRanker(
        RankerConfig(k=9, semantic_weight=2.0, keyword_weight=0.5)
    )

    semantic = ranker.fuse(semantic=[chunk])
    keyword = ranker.fuse(keyword=[chunk])

    assert semantic[0].score == pytest.approx(2 / (9 + 1))
    assert keyword[0].score == pytest.approx(0.5 / (9 + 1))


def test_ties_are_broken_deterministically_by_identifiers() -> None:
    alpha = _chunk("alpha")
    beta = _chunk("beta")
    # Same rank in different retrievers => equal RRF contribution; tie-breaker is id.
    ranker = HybridRanker(RankerConfig(k=0))

    first = ranker.fuse(semantic=[alpha], keyword=[beta])
    second = ranker.fuse(semantic=[alpha], keyword=[beta])

    expected = sorted([alpha.chunk_id, beta.chunk_id], key=str)
    assert [item.chunk_id for item in first] == expected
    assert [item.chunk_id for item in second] == expected
    assert first[0].score == pytest.approx(1.0)
    assert first[1].score == pytest.approx(1.0)


def test_negative_scores_do_not_break_ordering() -> None:
    negative = _chunk("negative", score=-5.0)
    positive = _chunk("positive", score=5.0)
    ranker = HybridRanker(RankerConfig(k=1))

    ranked = ranker.fuse(semantic=[negative, positive])

    assert [item.chunk.chunk_text for item in ranked] == ["negative", "positive"]


def test_invalid_ranker_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RankerConfig(k=-1)
    with pytest.raises(ValueError, match="weights"):
        RankerConfig(semantic_weight=-0.1)


def test_document_fusion_merges_multiple_chunks_per_document() -> None:
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()
    semantic_a1 = _chunk("a1", document_id=doc_a)
    semantic_a2 = _chunk("a2", document_id=doc_a)
    keyword_b = _chunk("b1", document_id=doc_b, source="keyword")
    ranker = HybridRanker(RankerConfig(k=1))

    ranked = ranker.fuse_documents(
        semantic=[semantic_a1, semantic_a2],
        keyword=[keyword_b],
    )

    assert {item.document_id for item in ranked} == {doc_a, doc_b}
    result_a = next(item for item in ranked if item.document_id == doc_a)
    result_b = next(item for item in ranked if item.document_id == doc_b)
    assert result_a.best_chunk.chunk_id == semantic_a1.chunk_id
    assert result_a.ranks == {"semantic": 1}
    assert result_b.ranks == {"keyword": 1}
    assert result_a.score == pytest.approx(0.5)
    assert result_b.score == pytest.approx(0.5)
