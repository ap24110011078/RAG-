"""Unit tests for PDF parsing (T035).

Covers page extraction, page numbers, heading/paragraph structure, OCR
fallback through the abstraction boundary, and corrupt-input handling.  Tests
use real in-memory PDFs generated with PyMuPDF, so they exercise the same
parser path used by the worker without any external infrastructure.
"""

from __future__ import annotations

import io

import pymupdf
import pytest

from app.rag.ocr import OCRResult
from app.rag.parser import ParserConfig, PDFParser, PDFParsingError


def build_structured_pdf() -> bytes:
    """Create a two-page PDF with headings and paragraphs."""
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Annual Report", fontsize=22)
    page.insert_text(
        (72, 110),
        "This paragraph describes the annual results and operating context.",
        fontsize=10,
    )
    page.insert_text((72, 150), "1. Revenue", fontsize=14)
    page.insert_text(
        (72, 176),
        "Revenue increased across every region during the fiscal year.",
        fontsize=10,
    )

    second = document.new_page()
    second.insert_text((72, 72), "2. Risks", fontsize=14)
    second.insert_text(
        (72, 100),
        "Currency volatility and supply chain disruption remain key risks.",
        fontsize=10,
    )
    raw = document.tobytes()
    document.close()
    return raw


class FakeOCRProvider:
    """Deterministic OCR double implementing the T035 protocol."""

    def __init__(self, text: str = "Scanned invoice content") -> None:
        self.text = text
        self.calls: list[tuple[int | None, str]] = []

    def extract_text(
        self,
        image: bytes,
        *,
        page_number: int | None = None,
        mime_type: str = "image/png",
    ) -> OCRResult:
        assert image, "parser must render a non-empty page image"
        self.calls.append((page_number, mime_type))
        return OCRResult(text=self.text, confidence=0.91, metadata={"engine": "fake"})


def test_parse_extracts_pages_and_structure() -> None:
    parsed = PDFParser().parse(build_structured_pdf(), filename="annual.pdf")

    assert parsed.filename == "annual.pdf"
    assert parsed.page_count == 2
    assert [page.page_number for page in parsed.pages] == [1, 2]
    assert parsed.is_ocr is False
    assert parsed.metadata["page_count"] == 2
    assert parsed.metadata["used_ocr"] is False

    first_page = parsed.pages[0]
    block_types = [block.block_type for block in first_page.blocks]
    assert "heading" in block_types
    assert "paragraph" in block_types

    headings = [block.text for block in first_page.blocks if block.block_type == "heading"]
    assert "Annual Report" in headings
    assert any("Revenue" in heading for heading in headings)
    assert all(block.page_number == 1 for block in first_page.blocks)

    second_page = parsed.pages[1]
    assert any(
        block.block_type == "heading" and "Risks" in block.text
        for block in second_page.blocks
    )
    assert "supply chain" in second_page.text


def test_parser_preserves_page_metadata() -> None:
    parsed = PDFParser().parse(build_structured_pdf())

    for page in parsed.pages:
        assert page.metadata["width"] > 0
        assert page.metadata["height"] > 0
        assert page.metadata["rotation"] == 0
        assert page.metadata["block_count"] == len(page.blocks)


def test_ocr_fallback_uses_provider_for_image_only_pages() -> None:
    document = pymupdf.open()
    document.new_page()  # deliberately blank / image-only
    raw = document.tobytes()
    document.close()

    provider = FakeOCRProvider("Invoice 42 total 100 EUR")
    parsed = PDFParser(ocr_provider=provider).parse(raw, filename="scan.pdf")

    assert parsed.is_ocr is True
    assert parsed.pages[0].is_ocr is True
    assert parsed.pages[0].text == "Invoice 42 total 100 EUR"
    assert parsed.pages[0].metadata["ocr_confidence"] == pytest.approx(0.91)
    assert parsed.pages[0].metadata["engine"] == "fake"
    assert provider.calls == [(1, "image/png")]
    assert parsed.metadata["used_ocr"] is True

    # OCR text must become structural blocks so the chunker can consume it.
    assert parsed.pages[0].blocks
    assert parsed.pages[0].blocks[0].text == "Invoice 42 total 100 EUR"
    assert parsed.pages[0].blocks[0].block_type == "paragraph"
    assert parsed.pages[0].blocks[0].metadata["source"] == "ocr"


def test_ocr_transcript_is_split_into_heading_and_paragraph_blocks() -> None:
    document = pymupdf.open()
    document.new_page()
    raw = document.tobytes()
    document.close()

    provider = FakeOCRProvider("2. Invoice Details\nTotal due: 100 EUR")
    parsed = PDFParser(ocr_provider=provider).parse(raw)

    blocks = parsed.pages[0].blocks
    assert [block.block_type for block in blocks] == ["heading", "paragraph"]
    assert blocks[0].text == "2. Invoice Details"
    assert blocks[1].text == "Total due: 100 EUR"


def test_ocr_is_not_called_when_text_layer_exists() -> None:
    provider = FakeOCRProvider()
    parsed = PDFParser(ocr_provider=provider).parse(build_structured_pdf())

    assert parsed.is_ocr is False
    assert provider.calls == []


def test_ocr_failure_keeps_empty_text_and_records_error() -> None:
    class BrokenOCR:
        def extract_text(
            self,
            image: bytes,
            *,
            page_number: int | None = None,
            mime_type: str = "image/png",
        ) -> OCRResult:
            raise RuntimeError("tesseract missing")

    document = pymupdf.open()
    document.new_page()
    raw = document.tobytes()
    document.close()

    parsed = PDFParser(ocr_provider=BrokenOCR()).parse(raw)

    assert parsed.pages[0].is_ocr is False
    assert "tesseract missing" in parsed.pages[0].metadata["ocr_error"]


def test_parser_accepts_streams_and_rewinds_them() -> None:
    stream = io.BytesIO(build_structured_pdf())
    stream.seek(5)

    parsed = PDFParser().parse(stream, filename="stream.pdf")

    assert parsed.page_count == 2
    assert stream.tell() == 5


def test_parser_rejects_non_pdf_bytes() -> None:
    with pytest.raises(PDFParsingError, match="not a valid PDF"):
        PDFParser().parse(b"plain text, not a pdf")


def test_parser_rejects_empty_input() -> None:
    with pytest.raises(PDFParsingError, match="empty"):
        PDFParser().parse(b"")


def test_parser_rejects_corrupt_pdf_payload() -> None:
    with pytest.raises(PDFParsingError):
        PDFParser().parse(b"%PDF-1.7\nthis is not a real pdf body")


def test_parser_config_thresholds_are_honoured() -> None:
    provider = FakeOCRProvider("OCR text")
    config = ParserConfig(ocr_min_text_chars=10_000)
    parsed = PDFParser(ocr_provider=provider, config=config).parse(
        build_structured_pdf()
    )

    # The threshold is huge, so even pages with text go through OCR.
    assert parsed.is_ocr is True
    assert len(provider.calls) == 2
