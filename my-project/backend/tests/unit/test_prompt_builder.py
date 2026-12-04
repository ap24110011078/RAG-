"""Deterministic tests for citation and grounded prompt builders (T050)."""

from __future__ import annotations

import uuid

import pytest

from app.rag.citation_builder import build_citations
from app.rag.hybrid_ranker import HybridRanker
from app.rag.prompt_builder import (
    NO_EVIDENCE_ANSWER,
    PromptBuilder,
    build_grounded_prompt,
)
from app.rag.retriever import RetrievedChunk


def _chunk(
    name: str,
    *,
    text: str | None = None,
    filename: str = "report.pdf",
    page: int | None = 2,
    heading: str | None = "Revenue",
    score: float = 0.9,
    metadata: dict[str, object] | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, name),
        document_id=uuid.uuid5(uuid.NAMESPACE_URL, f"doc-{name}"),
        chunk_text=text or f"Evidence text for {name}.",
        score=score,
        source="semantic",
        page_number=page,
        heading=heading,
        filename=filename,
        metadata=metadata or {"name": name},
    )


def test_citations_preserve_source_page_chunk_and_order() -> None:
    first = _chunk("first", page=3, heading="Results")
    second = _chunk("second", filename="appendix.pdf", page=None)

    citations = build_citations([first, second])

    assert [citation.index for citation in citations] == [1, 2]
    assert citations[0].document_id == first.document_id
    assert citations[0].chunk_id == first.chunk_id
    assert citations[0].filename == "report.pdf"
    assert citations[0].page_number == 3
    assert citations[0].heading == "Results"
    assert citations[1].page_number is None
    assert citations[1].label == "[2]"
    assert citations[0].to_dict()["chunk_id"] == str(first.chunk_id)


def test_citations_deduplicate_chunks_and_write_clean_snippets() -> None:
    chunk = _chunk("dupe", text="  Revenue\n\n increased   sharply.  ")

    citations = build_citations([chunk, chunk])

    assert len(citations) == 1
    assert citations[0].snippet == "Revenue increased sharply."


def test_citations_accept_ranked_chunks_and_cap_results() -> None:
    chunks = [_chunk(f"chunk-{index}") for index in range(4)]
    ranked = HybridRanker().fuse(semantic=chunks[:3], keyword=chunks[2:])

    citations = build_citations(ranked, max_citations=2)

    assert len(citations) == 2
    assert citations[0].sources
    assert citations[0].score == pytest.approx(ranked[0].score)


def test_empty_evidence_produces_safe_prompt_and_no_citations() -> None:
    prompt = build_grounded_prompt("What was revenue?")

    assert prompt.has_evidence is False
    assert prompt.citations == ()
    assert NO_EVIDENCE_ANSWER in prompt.user_prompt
    assert "Question:\nWhat was revenue?" in prompt.user_prompt


def test_prompt_labels_each_evidence_chunk_and_is_deterministic() -> None:
    evidence = [
        _chunk("a", text="Revenue was 10 million.", page=1),
        _chunk("b", text="Costs were 4 million.", page=2),
    ]
    builder = PromptBuilder(max_evidence_chars=1_000, max_citations=5)

    first = builder.build("How did revenue compare?", evidence)
    second = builder.build("How did revenue compare?", evidence)

    assert first == second
    assert first.has_evidence is True
    assert len(first.citations) == 2
    assert "[1] | filename=report.pdf | page=1" in first.evidence_text
    assert f"chunk_id={evidence[0].chunk_id}" in first.evidence_text
    assert "Revenue was 10 million." in first.user_prompt
    assert "[1], [2]" in first.user_prompt
    assert "Answer only from the evidence" in first.system_prompt


def test_prompt_respects_evidence_budget_and_flags_truncation() -> None:
    evidence = [
        _chunk("long", text="word " * 500),
        _chunk("later", text="This chunk cannot fit in the tiny budget."),
    ]
    prompt = PromptBuilder(max_evidence_chars=300, max_citations=8).build(
        "Summarise", evidence
    )

    assert prompt.truncated is True
    assert len(prompt.evidence_text) <= 300
    assert len(prompt.citations) == 1


@pytest.mark.parametrize("query", ["", "   "])
def test_prompt_rejects_empty_queries(query: str) -> None:
    with pytest.raises(ValueError):
        PromptBuilder().build(query)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_evidence_chars": 0}, "max_evidence_chars"),
        ({"max_citations": 0}, "max_citations"),
        ({"snippet_chars": 0}, "snippet_chars"),
    ],
)
def test_prompt_builder_rejects_invalid_limits(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        PromptBuilder(**kwargs)
