"""Unit tests for parent/child chunking and metadata (T037/T038)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest

from app.rag.chunker import ChunkingConfig, ParentChildChunker, chunk_document
from app.rag.parser import ParsedDocument, ParsedPage, TextBlock

DOCUMENT_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
UPLOADED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
REQUIRED_METADATA_KEYS = {
    "document_id",
    "filename",
    "page_number",
    "heading",
    "section",
    "document_type",
    "uploaded_at",
    "section_order",
    "chunk_order",
    "chunk_index",
    "token_count",
}


def make_document() -> ParsedDocument:
    page_one = ParsedPage(
        page_number=1,
        text="Policy\n\nIntro text.\n\nScope\n\nScope details.",
        blocks=[
            TextBlock(text="Policy", block_type="heading", page_number=1, level=1),
            TextBlock(
                text="This policy explains how documents are handled.",
                block_type="paragraph",
                page_number=1,
            ),
            TextBlock(text="Scope", block_type="heading", page_number=1, level=2),
            TextBlock(
                text="It applies to every department in the organisation.",
                block_type="paragraph",
                page_number=1,
            ),
        ],
    )
    page_two = ParsedPage(
        page_number=2,
        text="2. Retention\n\nRecords are kept for seven years.",
        blocks=[
            TextBlock(text="2. Retention", block_type="heading", page_number=2, level=2),
            TextBlock(
                text="Records are kept for seven years and then destroyed.",
                block_type="paragraph",
                page_number=2,
            ),
        ],
    )
    return ParsedDocument(
        pages=[page_one, page_two],
        filename="policy.pdf",
        metadata={"page_count": 2},
    )


def test_chunking_creates_parent_sections_and_child_chunks() -> None:
    result = chunk_document(
        make_document(),
        document_id=DOCUMENT_ID,
        filename="policy.pdf",
        uploaded_at=UPLOADED_AT,
    )

    assert result.section_count == 3
    assert [section.heading for section in result.sections] == [
        "Policy",
        "Scope",
        "2. Retention",
    ]
    assert result.chunk_count == 3

    for section in result.sections:
        assert section.chunks, "each parent section must produce child chunks"
        assert section.text
        assert section.start_offset is not None
        assert section.end_offset is not None
        assert section.end_offset > section.start_offset
        for chunk in section.chunks:
            assert chunk.section_index == section.section_order
            assert chunk.text.strip()
            assert chunk.heading == section.heading

    # Chunk indices are globally sequential and chunk_order is section-local.
    assert [chunk.chunk_index for chunk in result.chunks] == [0, 1, 2]
    assert [chunk.chunk_order for chunk in result.chunks] == [0, 0, 0]


def test_chunk_metadata_is_enriched_with_source_fields() -> None:
    result = chunk_document(
        make_document(),
        document_id=DOCUMENT_ID,
        filename="policy.pdf",
        uploaded_at=UPLOADED_AT,
    )

    first = result.chunks[0]
    assert REQUIRED_METADATA_KEYS <= first.metadata.keys()
    assert first.metadata["document_id"] == str(DOCUMENT_ID)
    assert first.metadata["filename"] == "policy.pdf"
    assert first.metadata["document_type"] == "pdf"
    assert first.metadata["page_number"] == 1
    assert first.metadata["page_numbers"] == [1]
    assert first.metadata["heading"] == "Policy"
    assert first.metadata["section"] == "Policy"
    assert first.metadata["section_title"] == "Policy"
    assert first.metadata["section_order"] == 0
    assert first.metadata["chunk_order"] == 0
    assert first.metadata["chunk_index"] == 0
    assert first.metadata["token_count"] == first.token_count
    assert first.metadata["uploaded_at"] == UPLOADED_AT.isoformat()

    retention = result.chunks[-1]
    assert retention.page_number == 2
    assert retention.metadata["page_numbers"] == [2]
    assert retention.metadata["section"] == "2. Retention"


def test_multipage_section_records_all_pages() -> None:
    document = ParsedDocument(
        pages=[
            ParsedPage(
                page_number=1,
                text="Overview\n\nPart one.",
                blocks=[
                    TextBlock(text="Overview", block_type="heading", page_number=1),
                    TextBlock(text="Part one.", block_type="paragraph", page_number=1),
                ],
            ),
            ParsedPage(
                page_number=2,
                text="Part two continues.",
                blocks=[
                    TextBlock(text="Part two continues.", block_type="paragraph", page_number=2)
                ],
            ),
        ],
        filename="multi.pdf",
    )

    result = chunk_document(document, document_id=DOCUMENT_ID, filename="multi.pdf")

    assert result.section_count == 1
    section = result.sections[0]
    assert section.metadata["pages"] == [1, 2]
    assert section.page_number == 1
    assert result.chunks[0].metadata["page_numbers"] == [1, 2]


def test_long_sections_split_into_overlapping_chunks() -> None:
    sentence = "The quick brown fox jumps over the lazy dog. "
    long_text = sentence * 40  # ~1800 chars
    document = ParsedDocument(
        pages=[
            ParsedPage(
                page_number=1,
                text=long_text,
                blocks=[TextBlock(text=long_text, block_type="paragraph", page_number=1)],
            )
        ]
    )
    config = ChunkingConfig(max_chunk_chars=120, min_chunk_chars=20, overlap_chars=30)

    result = ParentChildChunker(config).chunk(
        document,
        document_id=DOCUMENT_ID,
        filename="long.pdf",
    )

    assert result.section_count == 1
    assert result.chunk_count > 1
    chunks = result.chunks
    assert [chunk.chunk_order for chunk in chunks] == list(range(len(chunks)))
    assert len({chunk.chunk_index for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.text
        assert len(chunk.text) <= int(config.max_chunk_chars * 1.25)
        assert chunk.metadata["section"] == "Section 1"
        assert chunk.metadata["heading"] is None


def test_preamble_without_heading_gets_synthetic_section_title() -> None:
    document = ParsedDocument(
        pages=[
            ParsedPage(
                page_number=1,
                text="Preamble text.",
                blocks=[
                    TextBlock(text="Preamble text.", block_type="paragraph", page_number=1)
                ],
            )
        ]
    )

    result = chunk_document(document, document_id=DOCUMENT_ID, filename="preamble.pdf")

    assert result.section_count == 1
    assert result.sections[0].heading is None
    assert result.chunks[0].metadata["section"] == "Section 1"


def test_empty_document_produces_no_chunks() -> None:
    document = ParsedDocument(pages=[ParsedPage(page_number=1, text="", blocks=[])])

    result = chunk_document(document, document_id=DOCUMENT_ID, filename="empty.pdf")

    assert result.section_count == 0
    assert result.chunk_count == 0


def test_chunking_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="max_chunk_chars"):
        ChunkingConfig(max_chunk_chars=0)
    with pytest.raises(ValueError, match="overlap_chars"):
        ChunkingConfig(max_chunk_chars=100, overlap_chars=100)
    with pytest.raises(ValueError, match="min_chunk_chars"):
        ChunkingConfig(min_chunk_chars=-1)
