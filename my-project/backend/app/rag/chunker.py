"""Parent-section extraction and child chunk creation (T037).

The chunker consumes the structured output of :mod:`app.rag.parser` and:

1. groups consecutive blocks into *parent sections* (a heading plus its body),
2. splits each parent section into overlapping *child chunks* suitable for
   embedding and keyword search,
3. attaches the FR-011 metadata via :mod:`app.rag.metadata` (T038).

Persistence (T041) and worker orchestration (T042) are intentionally out of
scope.  All outputs are plain dataclasses that can be persisted later.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.rag.metadata import build_chunk_metadata
from app.rag.parser import ParsedDocument, TextBlock
from app.rag.text_normalizer import (
    estimate_token_count,
    normalize_chunk_text,
    normalize_heading,
    normalize_text,
)


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Parent/child sizing configuration."""

    max_chunk_chars: int = 1200
    min_chunk_chars: int = 80
    overlap_chars: int = 150

    def __post_init__(self) -> None:
        if self.max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be positive")
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars must not be negative")
        if self.overlap_chars < 0:
            raise ValueError("overlap_chars must not be negative")
        if self.overlap_chars >= self.max_chunk_chars:
            raise ValueError("overlap_chars must be smaller than max_chunk_chars")


@dataclass(slots=True)
class ChunkData:
    """One child retrieval chunk before persistence."""

    text: str
    chunk_order: int
    chunk_index: int
    section_index: int
    page_number: int | None
    heading: str | None
    token_count: int
    start_offset: int | None = None
    end_offset: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SectionData:
    """One parent retrieval section before persistence."""

    heading: str | None
    text: str
    page_number: int | None
    section_order: int
    start_offset: int | None = None
    end_offset: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    chunks: list[ChunkData] = field(default_factory=list)


@dataclass(slots=True)
class ChunkingResult:
    """Result of chunking one parsed document."""

    sections: list[SectionData]
    chunks: list[ChunkData]

    @property
    def section_count(self) -> int:
        return len(self.sections)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


class ParentChildChunker:
    """Build parent sections and child chunks from a parsed document."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def chunk(
        self,
        document: ParsedDocument,
        *,
        document_id: str | uuid.UUID,
        filename: str | None = None,
        document_type: str = "pdf",
        uploaded_at: datetime | str | None = None,
    ) -> ChunkingResult:
        """Chunk ``document`` and enrich every child chunk with metadata.

        Args:
            document: Parsed PDF output from :class:`~app.rag.parser.PDFParser`.
            document_id: UUID of the persisted ``Document`` row.
            filename: Original filename; falls back to the parsed document's
                filename or ``"document.pdf"``.
            document_type: Logical document type recorded in metadata.
            uploaded_at: Optional upload timestamp copied to chunk metadata.
        """
        resolved_filename = filename or document.filename or "document.pdf"
        sections = self._build_sections(document)
        chunks: list[ChunkData] = []

        for section in sections:
            section_title = section.heading or f"Section {section.section_order + 1}"
            section_page_numbers = _as_page_numbers(section.metadata.get("pages"))
            global_index = len(chunks)

            for local_index, piece in enumerate(
                _split_text(
                    section.text,
                    max_chars=self.config.max_chunk_chars,
                    min_chars=self.config.min_chunk_chars,
                    overlap_chars=self.config.overlap_chars,
                )
            ):
                token_count = estimate_token_count(piece)
                chunk = ChunkData(
                    text=piece,
                    chunk_order=local_index,
                    chunk_index=global_index + local_index,
                    section_index=section.section_order,
                    page_number=section.page_number,
                    heading=section.heading,
                    token_count=token_count,
                    metadata=build_chunk_metadata(
                        document_id=document_id,
                        filename=resolved_filename,
                        document_type=document_type,
                        uploaded_at=uploaded_at,
                        page_number=section.page_number,
                        page_numbers=section_page_numbers,
                        heading=section.heading,
                        section_title=section_title,
                        section_order=section.section_order,
                        chunk_order=local_index,
                        chunk_index=global_index + local_index,
                        token_count=token_count,
                    ),
                )
                section.chunks.append(chunk)
                chunks.append(chunk)

        return ChunkingResult(sections=sections, chunks=chunks)

    # ------------------------------------------------------------------ #
    # Parent sections                                                     #
    # ------------------------------------------------------------------ #
    def _build_sections(self, document: ParsedDocument) -> list[SectionData]:
        grouped: list[list[TextBlock]] = []
        current: list[TextBlock] = []

        for block in document.blocks:
            if block.block_type == "heading":
                if current:
                    grouped.append(current)
                current = [block]
            else:
                current.append(block)
        if current:
            grouped.append(current)

        sections: list[SectionData] = []
        cursor = 0
        for blocks in grouped:
            first = blocks[0] if blocks else None
            is_heading_first = first is not None and first.block_type == "heading"
            heading_block = first if is_heading_first else None
            content_blocks = blocks[1:] if is_heading_first else blocks

            heading = normalize_heading(heading_block.text) if heading_block else None
            body_parts = [
                normalize_text(block.text)
                for block in content_blocks
                if block.text and block.text.strip()
            ]
            body = "\n\n".join(part for part in body_parts if part)
            section_text = "\n\n".join(part for part in (heading, body) if part)
            if not section_text.strip():
                continue

            pages = sorted({block.page_number for block in blocks})
            page_number = first.page_number if first is not None else None
            end_offset = cursor + len(section_text)
            section = SectionData(
                heading=heading,
                text=section_text,
                page_number=page_number,
                section_order=len(sections),
                start_offset=cursor,
                end_offset=end_offset,
                metadata={
                    "level": (heading_block.level if heading_block else 0),
                    "pages": pages,
                    "block_types": sorted({block.block_type for block in blocks}),
                },
            )
            sections.append(section)
            cursor = end_offset + 2  # account for the join separator

        # ``section_order`` is the authoritative contiguous index.
        for index, section in enumerate(sections):
            section.section_order = index
        return sections


# ---------------------------------------------------------------------- #
# Child splitting                                                         #
# ---------------------------------------------------------------------- #


def _split_text(
    text: str,
    *,
    max_chars: int,
    min_chars: int,
    overlap_chars: int,
) -> list[str]:
    """Split ``text`` into overlapping windows at natural boundaries."""
    cleaned = normalize_chunk_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            window = cleaned[start:end]
            minimum_break = int(len(window) * 0.5)

            candidates: list[tuple[int, int]] = [
                (window.rfind("\n\n"), 0),
                (window.rfind(". "), 1),
                (window.rfind("? "), 1),
                (window.rfind("! "), 1),
                (window.rfind(" "), 0),
            ]
            viable = [(index, inc) for index, inc in candidates if index >= minimum_break]
            if viable:
                split_index, increment = max(viable, key=lambda item: item[0])
                end = start + split_index + increment

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break

        next_start = end - overlap_chars
        if next_start <= start:
            next_start = start + 1
        while next_start < length and cleaned[next_start].isspace():
            next_start += 1
        if next_start <= start:
            next_start = start + 1
        start = next_start

    # Merge a tiny trailing fragment into the previous chunk where it fits.
    if len(chunks) > 1 and len(chunks[-1]) < min_chars:
        merged = _merge_overlapping(chunks[-2], chunks[-1])
        if len(merged) <= int(max_chars * 1.25):
            chunks.pop()
            chunks[-1] = merged

    return chunks


def _merge_overlapping(previous: str, tail: str) -> str:
    """Join ``tail`` to ``previous`` without duplicating an overlap prefix."""
    max_overlap = min(len(previous), len(tail))
    for size in range(max_overlap, 0, -1):
        if previous.endswith(tail[:size]):
            return previous + tail[size:]
    return f"{previous} {tail}"


def _as_page_numbers(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return sorted({int(page) for page in value if page is not None})


def chunk_document(
    document: ParsedDocument,
    *,
    document_id: str | uuid.UUID,
    filename: str | None = None,
    document_type: str = "pdf",
    uploaded_at: datetime | str | None = None,
    config: ChunkingConfig | None = None,
) -> ChunkingResult:
    """Convenience wrapper around :class:`ParentChildChunker`."""
    return ParentChildChunker(config=config).chunk(
        document,
        document_id=document_id,
        filename=filename,
        document_type=document_type,
        uploaded_at=uploaded_at,
    )


__all__ = [
    "ChunkData",
    "ChunkingConfig",
    "ChunkingResult",
    "ParentChildChunker",
    "SectionData",
    "chunk_document",
]
