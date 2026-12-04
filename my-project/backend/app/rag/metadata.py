"""Chunk metadata enrichment (T038).

Every retrieval chunk must be traceable back to its source document and
location.  This module builds the metadata dictionary required by FR-011 and
plan.md §5.5:

``document_id``, ``filename``, ``page_number``, ``heading``, ``section``,
``document_type``, ``uploaded_at`` plus ordering/token diagnostics.

It does not persist anything; the chunker (T037) calls
:func:`build_chunk_metadata` while creating each child chunk, and the worker
pipeline (T042) later writes the result alongside the chunk row.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any


def _iso_timestamp(value: datetime | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _normalise_id(value: str | uuid.UUID) -> str:
    return str(value)


def _unique_positive(values: Sequence[int] | None) -> list[int]:
    if not values:
        return []
    return sorted({int(value) for value in values if value is not None})


def build_chunk_metadata(
    *,
    document_id: str | uuid.UUID,
    filename: str,
    document_type: str = "pdf",
    uploaded_at: datetime | str | None = None,
    page_number: int | None = None,
    page_numbers: Sequence[int] | None = None,
    heading: str | None = None,
    section_title: str | None = None,
    section_order: int = 0,
    chunk_order: int = 0,
    chunk_index: int = 0,
    token_count: int = 0,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the metadata payload attached to one child chunk.

    Args:
        document_id: Owning document UUID (stringified in the result).
        filename: Original uploaded filename.
        document_type: Logical document type, e.g. ``"pdf"``.
        uploaded_at: Upload timestamp, serialised to ISO-8601 when provided.
        page_number: 1-based page where the chunk starts.
        page_numbers: All pages the parent section touches.
        heading: Nearest heading for the chunk.
        section_title: Human-readable parent section label.
        section_order: 0-based order of the parent section in the document.
        chunk_order: 0-based order of the chunk within its parent section.
        chunk_index: 0-based order of the chunk in the whole document.
        token_count: Estimated token count for the chunk text.
        extra: Additional metadata to merge (required keys take precedence).

    Returns:
        JSON-serialisable metadata dictionary.
    """
    metadata: dict[str, Any] = dict(extra or {})
    metadata.update(
        {
            "document_id": _normalise_id(document_id),
            "filename": filename,
            "document_type": document_type,
            "uploaded_at": _iso_timestamp(uploaded_at),
            "page_number": page_number,
            "page_numbers": _unique_positive(page_numbers) or (
                [page_number] if page_number is not None else []
            ),
            "heading": heading,
            "section": section_title,
            "section_title": section_title,
            "section_order": section_order,
            "chunk_order": chunk_order,
            "chunk_index": chunk_index,
            "token_count": token_count,
        }
    )
    return metadata


__all__ = ["build_chunk_metadata"]
