"""PDF parsing using PyMuPDF (T035).

Responsibilities
----------------
Extract per-page text and lightweight structure from PDF documents:

* page numbers (1-based) and page metadata,
* heading / paragraph / list / table blocks,
* a document-level metadata dictionary,
* an OCR fallback boundary for image-only or scanned pages.

Normalisation (T036), chunking (T037), metadata enrichment (T038) and
persistence (T041/T042) deliberately live elsewhere.  The parser returns
plain dataclasses so it can be unit-tested without a database.

The concrete OCR engine (Tesseract) is supplied by T043; this module only
depends on the :class:`~app.rag.ocr.OCRProvider` protocol.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal

import pymupdf

from app.core.exceptions import DocumentProcessingError
from app.core.logging import get_logger
from app.rag.ocr import OCRProvider

logger = get_logger(__name__)

BlockType = Literal["heading", "paragraph", "list", "table", "other"]

_HEADING_NUMBER_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)*[.)]?\s+"  # 1, 1.2, 2.3.4
    r"|[IVXLC]+[.)]\s+"  # Roman numerals
    r"|[A-Z][.)]\s+"  # A. / B)
    r"|(?:chapter|section|article|appendix|part)\b"  # Named headings
    r")",
    re.IGNORECASE,
)
_LIST_PREFIX_RE = re.compile(r"^(?:[-*•‣◦]|\d+[.)]|[a-zA-Z][.)])\s+")


class PDFParsingError(DocumentProcessingError):
    """Raised when a PDF cannot be opened or parsed."""

    error_code = "PDF_PARSING_ERROR"


@dataclass(frozen=True, slots=True)
class ParserConfig:
    """Tunable parsing thresholds (all conservative defaults)."""

    # Pages with fewer non-whitespace characters are candidates for OCR.
    ocr_min_text_chars: int = 20
    # Render resolution used when handing a page to an OCR provider.
    ocr_dpi: int = 200
    # A line is a heading when its font is at least this much larger than body.
    heading_size_ratio: float = 1.15
    # Headings are short; longer spans stay paragraphs even if bold/large.
    heading_max_chars: int = 160
    # Detect tabular structures with PyMuPDF's table finder.
    extract_tables: bool = True


@dataclass(slots=True)
class TextBlock:
    """A structural block extracted from a PDF page."""

    text: str
    block_type: BlockType
    page_number: int
    level: int = 0
    bbox: tuple[float, float, float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedPage:
    """Text and structure for a single PDF page."""

    page_number: int
    text: str
    blocks: list[TextBlock] = field(default_factory=list)
    is_ocr: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedDocument:
    """Result of parsing one PDF document."""

    pages: list[ParsedPage]
    filename: str | None = None
    source_type: str = "pdf"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        """Number of parsed pages."""
        return len(self.pages)

    @property
    def is_ocr(self) -> bool:
        """True when at least one page required OCR."""
        return any(page.is_ocr for page in self.pages)

    @property
    def blocks(self) -> list[TextBlock]:
        """All blocks in document order."""
        return [block for page in self.pages for block in page.blocks]

    @property
    def full_text(self) -> str:
        """Concatenated page text separated by blank lines."""
        return "\n\n".join(page.text for page in self.pages if page.text)


class PDFParser:
    """Parse PDF bytes or files into :class:`ParsedDocument`."""

    def __init__(
        self,
        *,
        ocr_provider: OCRProvider | None = None,
        config: ParserConfig | None = None,
    ) -> None:
        self.ocr_provider = ocr_provider
        self.config = config or ParserConfig()

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #
    def parse(
        self,
        source: bytes | bytearray | memoryview | str | Path | BinaryIO,
        *,
        filename: str | None = None,
    ) -> ParsedDocument:
        """Parse ``source`` into a :class:`ParsedDocument`.

        ``source`` may be raw PDF bytes, a filesystem path, or a readable
        binary stream.  Streams are rewound to their original position.

        Raises:
            PDFParsingError: If the PDF is corrupt, encrypted, empty, or the
                underlying library raises while reading pages.
        """
        raw = _read_source(source)
        if not raw:
            raise PDFParsingError("PDF document is empty")
        if not raw.lstrip().startswith(b"%PDF"):
            raise PDFParsingError("Source is not a valid PDF document")

        try:
            # PyMuPDF's runtime type stubs are incomplete, so the parsed handles
            # are treated as Any internally while the public API stays typed.
            document: Any = pymupdf.open(  # type: ignore[no-untyped-call]
                stream=raw, filetype="pdf"
            )
        except Exception as exc:  # PyMuPDF raises several unrelated types
            raise PDFParsingError(f"Unable to open PDF document: {exc}") from exc

        try:
            if getattr(document, "needs_pass", False):
                raise PDFParsingError("Encrypted PDF documents are not supported")
            if document.page_count == 0:
                raise PDFParsingError("PDF document contains no pages")

            body_font_size = self._compute_body_font_size(document)
            pages = [
                self._parse_page(
                    document.load_page(index),
                    page_number,
                    body_font_size,
                )
                for page_number, index in enumerate(
                    range(document.page_count), start=1
                )
            ]
            metadata = _document_metadata(document)
        except PDFParsingError:
            raise
        except Exception as exc:
            raise PDFParsingError(f"Failed to parse PDF document: {exc}") from exc
        finally:
            document.close()

        metadata.update(
            {
                "page_count": len(pages),
                "used_ocr": any(page.is_ocr for page in pages),
                "filename": filename,
            }
        )
        logger.info(
            "pdf_parsed",
            filename=filename,
            page_count=len(pages),
            used_ocr=metadata["used_ocr"],
        )
        return ParsedDocument(
            pages=pages,
            filename=filename,
            metadata=metadata,
        )

    # ------------------------------------------------------------------ #
    # Page extraction                                                     #
    # ------------------------------------------------------------------ #
    def _parse_page(
        self,
        page: Any,
        page_number: int,
        body_font_size: float,
    ) -> ParsedPage:
        raw_text = page.get_text("text") or ""
        ocr_metadata: dict[str, Any] = {}
        is_ocr = False

        if self._should_use_ocr(raw_text) and self.ocr_provider is not None:
            ocr_text, ocr_metadata = self._run_ocr(page, page_number)
            if ocr_text.strip():
                raw_text = ocr_text
                is_ocr = True

        blocks = self._extract_blocks(page, page_number, body_font_size)
        if is_ocr:
            # The text layer is empty/insufficient, so structure must come from
            # the OCR transcript; otherwise downstream chunking would see a
            # populated page text but no blocks to group.
            blocks = _blocks_from_ocr_text(raw_text, page_number)
        return ParsedPage(
            page_number=page_number,
            text=raw_text.strip(),
            blocks=blocks,
            is_ocr=is_ocr,
            metadata={
                "width": round(float(page.rect.width), 3),
                "height": round(float(page.rect.height), 3),
                "rotation": int(page.rotation),
                "block_count": len(blocks),
                **ocr_metadata,
            },
        )

    def _should_use_ocr(self, text: str) -> bool:
        return len(text.strip()) < self.config.ocr_min_text_chars

    def _run_ocr(
        self,
        page: Any,
        page_number: int,
    ) -> tuple[str, dict[str, Any]]:
        assert self.ocr_provider is not None
        try:
            pixmap = page.get_pixmap(dpi=self.config.ocr_dpi)
            image_bytes = pixmap.tobytes("png")
            result = self.ocr_provider.extract_text(
                image_bytes,
                page_number=page_number,
                mime_type="image/png",
            )
        except Exception as exc:
            # OCR is a best-effort fallback: keep the (empty) text layer and
            # record the failure so processing can decide to fail the doc.
            logger.warning(
                "pdf_ocr_failed",
                page_number=page_number,
                error=str(exc),
            )
            return "", {"ocr_error": str(exc)}
        return result.text, {
            "ocr_confidence": result.confidence,
            **result.metadata,
        }

    # ------------------------------------------------------------------ #
    # Structure extraction                                                #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _compute_body_font_size(document: Any) -> float:
        """Character-weighted modal font size across the whole document."""
        weights: dict[float, int] = {}
        for index in range(int(document.page_count)):
            page = document.load_page(index)
            raw = page.get_text("dict")
            for block in raw.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = str(span.get("text", "")).strip()
                        if not text:
                            continue
                        size = round(float(span.get("size", 0.0)), 1)
                        weights[size] = weights.get(size, 0) + len(text)
        if not weights:
            return 10.0
        return max(weights.items(), key=lambda item: item[1])[0]

    def _extract_blocks(
        self,
        page: Any,
        page_number: int,
        body_font_size: float,
    ) -> list[TextBlock]:
        table_boxes: list[tuple[float, float, float, float]] = []
        blocks: list[TextBlock] = []

        if self.config.extract_tables:
            blocks.extend(self._extract_tables(page, page_number, table_boxes))

        raw = page.get_text("dict")
        for raw_block in raw.get("blocks", []):
            if raw_block.get("type") != 0:
                continue

            pending_lines: list[str] = []
            pending_bbox: tuple[float, float, float, float] | None = None

            def flush_pending() -> None:
                nonlocal pending_lines, pending_bbox
                if not pending_lines:
                    return
                text = "\n".join(pending_lines).strip()
                if text:
                    blocks.append(
                        TextBlock(
                            text=text,
                            block_type=(
                                "list"
                                if _LIST_PREFIX_RE.match(text)
                                else "paragraph"
                            ),
                            page_number=page_number,
                            bbox=pending_bbox,
                        )
                    )
                pending_lines = []
                pending_bbox = None

            for line in raw_block.get("lines", []):
                spans = [
                    span
                    for span in line.get("spans", [])
                    if str(span.get("text", "")).strip()
                ]
                if not spans:
                    continue

                line_bbox = _bbox(line.get("bbox"))
                if line_bbox is not None and _inside_any(line_bbox, table_boxes):
                    continue

                text = "".join(str(span.get("text", "")) for span in spans).strip()
                if not text:
                    continue

                max_size = max(float(span.get("size", body_font_size)) for span in spans)
                is_bold = any(_span_is_bold(span) for span in spans)

                if self._looks_like_heading(text, max_size, is_bold, body_font_size):
                    flush_pending()
                    blocks.append(
                        TextBlock(
                            text=text,
                            block_type="heading",
                            page_number=page_number,
                            level=_heading_level(max_size, body_font_size),
                            bbox=line_bbox,
                            metadata={
                                "font_size": round(max_size, 2),
                                "bold": is_bold,
                            },
                        )
                    )
                else:
                    pending_lines.append(text)
                    if pending_bbox is None:
                        pending_bbox = line_bbox

            flush_pending()

        blocks.sort(key=lambda block: _block_sort_key(block))
        return blocks

    def _extract_tables(
        self,
        page: Any,
        page_number: int,
        table_boxes: list[tuple[float, float, float, float]],
    ) -> list[TextBlock]:
        try:
            finder = page.find_tables()
        except Exception as exc:  # pragma: no cover - depends on page content
            logger.debug("pdf_table_detection_failed", page_number=page_number, error=str(exc))
            return []

        blocks: list[TextBlock] = []
        for table in getattr(finder, "tables", []):
            bbox = _bbox(getattr(table, "bbox", None))
            if bbox is not None:
                table_boxes.append(bbox)
            try:
                rows = table.extract()
            except Exception:  # pragma: no cover - malformed table geometry
                continue

            lines: list[str] = []
            for row in rows or []:
                cells = [
                    str(cell).strip()
                    for cell in row
                    if cell is not None and str(cell).strip()
                ]
                if cells:
                    lines.append(" | ".join(cells))
            text = "\n".join(lines).strip()
            if text:
                blocks.append(
                    TextBlock(
                        text=text,
                        block_type="table",
                        page_number=page_number,
                        bbox=bbox,
                        metadata={"row_count": len(rows or [])},
                    )
                )
        return blocks

    def _looks_like_heading(
        self,
        text: str,
        font_size: float,
        is_bold: bool,
        body_font_size: float,
    ) -> bool:
        if len(text) > self.config.heading_max_chars:
            return False
        if "\n" in text:
            return False

        size_signal = font_size >= body_font_size * self.config.heading_size_ratio
        numbered_signal = bool(_HEADING_NUMBER_RE.match(text)) and len(text) <= 120
        all_caps_signal = (
            len(text) >= 3 and text.isupper() and len(text.split()) <= 12
        )
        bold_signal = is_bold and len(text) <= 100

        return size_signal or numbered_signal or all_caps_signal or bold_signal


# ---------------------------------------------------------------------- #
# Helpers                                                                 #
# ---------------------------------------------------------------------- #


def _read_source(
    source: bytes | bytearray | memoryview | str | Path | BinaryIO,
) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "read"):
        original_position = source.tell() if hasattr(source, "tell") else 0
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(original_position)
        if isinstance(data, str):
            raise PDFParsingError("PDF source stream must be opened in binary mode")
        return bytes(data)
    raise PDFParsingError(f"Unsupported PDF source type: {type(source).__name__}")


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    try:
        x0, y0, x1, y1 = value
    except (TypeError, ValueError):
        return None
    return (float(x0), float(y0), float(x1), float(y1))


def _inside_any(
    inner: tuple[float, float, float, float],
    outers: list[tuple[float, float, float, float]],
) -> bool:
    ix0, iy0, ix1, iy1 = inner
    for ox0, oy0, ox1, oy1 in outers:
        if ix0 >= ox0 - 1 and iy0 >= oy0 - 1 and ix1 <= ox1 + 1 and iy1 <= oy1 + 1:
            return True
    return False


def _blocks_from_ocr_text(text: str, page_number: int) -> list[TextBlock]:
    """Build coarse structural blocks from an OCR transcript.

    OCR does not expose font information, so paragraphs are separated by blank
    lines and short numbered/upper-case lines are treated as headings.
    """
    blocks: list[TextBlock] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if not paragraph:
            return
        blocks.append(
            TextBlock(
                text=" ".join(paragraph),
                block_type="paragraph",
                page_number=page_number,
                metadata={"source": "ocr"},
            )
        )
        paragraph.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue
        is_heading = len(line) <= 120 and (
            bool(_HEADING_NUMBER_RE.match(line))
            or (line.isupper() and len(line.split()) <= 12)
        )
        if is_heading:
            flush_paragraph()
            blocks.append(
                TextBlock(
                    text=line,
                    block_type="heading",
                    page_number=page_number,
                    level=2,
                    metadata={"source": "ocr"},
                )
            )
        else:
            paragraph.append(line)

    flush_paragraph()
    return blocks


def _block_sort_key(block: TextBlock) -> tuple[float, float]:
    if block.bbox is None:
        return (0.0, 0.0)
    return (block.bbox[1], block.bbox[0])


def _span_is_bold(span: dict[str, Any]) -> bool:
    font = str(span.get("font", "")).lower()
    flags = int(span.get("flags", 0))
    # PyMuPDF flag bit 16 marks bold spans; font-name check catches the rest.
    return "bold" in font or bool(flags & 16)


def _heading_level(font_size: float, body_font_size: float) -> int:
    if body_font_size <= 0:
        return 1
    ratio = font_size / body_font_size
    if ratio >= 1.6:
        return 1
    if ratio >= 1.3:
        return 2
    return 3


def _document_metadata(document: Any) -> dict[str, Any]:
    raw = document.metadata or {}
    allowed = ("title", "author", "subject", "keywords", "creator", "producer")
    metadata = {key: raw.get(key) for key in allowed if raw.get(key)}
    if raw.get("creationDate"):
        metadata["creation_date"] = raw["creationDate"]
    if raw.get("modDate"):
        metadata["modification_date"] = raw["modDate"]
    metadata["format"] = raw.get("format") or "PDF"
    return metadata


def parse_pdf(
    source: bytes | bytearray | memoryview | str | Path | BinaryIO,
    *,
    filename: str | None = None,
    ocr_provider: OCRProvider | None = None,
    config: ParserConfig | None = None,
) -> ParsedDocument:
    """Convenience wrapper around :class:`PDFParser`."""
    return PDFParser(ocr_provider=ocr_provider, config=config).parse(
        source, filename=filename
    )


__all__ = [
    "PDFParser",
    "PDFParsingError",
    "ParserConfig",
    "ParsedDocument",
    "ParsedPage",
    "TextBlock",
    "parse_pdf",
]
