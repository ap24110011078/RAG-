"""OCR provider abstraction and Tesseract implementation (T035/T043).

The parser (:mod:`app.rag.parser`) is written against this small protocol so
scanned/image-only PDF pages can be transcribed without coupling the parser to
a concrete OCR engine.  :class:`TesseractOCRProvider` is the concrete engine
used by the worker; it imports PyTesseract lazily, reports a clear error when
the Tesseract binary is absent, and never fabricates text.
"""

from __future__ import annotations

import io
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from app.core.logging import get_logger

logger = get_logger(__name__)


class OCRUnavailableError(RuntimeError):
    """Raised when the OCR engine/binary cannot be found or initialised."""


class OCRProcessingError(RuntimeError):
    """Raised when an image cannot be decoded or OCR inference fails."""


@dataclass(frozen=True, slots=True)
class OCRResult:
    """Text returned by an OCR provider for one rendered page/image."""

    text: str
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("OCR confidence must be between 0.0 and 1.0")


@runtime_checkable
class OCRProvider(Protocol):
    """Contract implemented by OCR engines (e.g. Tesseract in T043).

    Implementations are synchronous because they are invoked from a Celery
    worker where blocking CPU-bound work is expected and isolation is handled
    by the worker process.
    """

    def extract_text(
        self,
        image: bytes,
        *,
        page_number: int | None = None,
        mime_type: str = "image/png",
    ) -> OCRResult:
        """Extract text from a rendered page image.

        Args:
            image: Encoded image bytes (PNG by default).
            page_number: 1-based source page number, for provider diagnostics.
            mime_type: MIME type of ``image``.

        Returns:
            :class:`OCRResult` containing the recognised text.
        """
        ...


# ---------------------------------------------------------------------- #
# Tesseract implementation (T043)                                        #
# ---------------------------------------------------------------------- #

TesseractLoader = Callable[[], Any]


def _load_tesseract_module() -> Any:
    """Import PyTesseract lazily so the core API does not pay the cost."""
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise OCRUnavailableError(
            "pytesseract is not installed; OCR is unavailable. Install "
            "'pytesseract' plus the Tesseract binary and retry."
        ) from exc
    return pytesseract


def _decode_image(image: bytes) -> Any:
    """Decode image bytes with Pillow, raising a clear error on bad input."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise OCRUnavailableError(
            "Pillow is required for OCR image decoding but is not installed."
        ) from exc

    try:
        decoded: Any = Image.open(io.BytesIO(image))
        decoded.load()
    except Exception as exc:
        raise OCRProcessingError(f"Unable to decode OCR image: {exc}") from exc

    if decoded.mode not in {"L", "RGB"}:
        decoded = decoded.convert("RGB")
    return decoded


def _assemble_tesseract_text(data: dict[str, Any]) -> str:
    """Reconstruct newline-separated text from ``image_to_data`` output."""
    texts = data.get("text", []) or []
    if not isinstance(texts, (list, tuple)):
        return ""

    # Group words into their original lines when the geometry columns exist.
    if all(key in data for key in ("block_num", "par_num", "line_num")):
        lines: dict[tuple[int, int, int], list[str]] = {}
        for index, word in enumerate(texts):
            cleaned = str(word or "").strip()
            if not cleaned:
                continue
            key = (
                int(data["block_num"][index]),
                int(data["par_num"][index]),
                int(data["line_num"][index]),
            )
            lines.setdefault(key, []).append(cleaned)
        return "\n".join(" ".join(words) for words in lines.values())

    return " ".join(str(word).strip() for word in texts if str(word or "").strip())


def _confidence_scores(data: dict[str, Any]) -> list[float]:
    scores: list[float] = []
    for raw in data.get("conf", []) or []:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            scores.append(value)
    return scores


class TesseractOCRProvider:
    """OCR provider backed by the Tesseract engine (via PyTesseract).

    The engine is resolved on first use.  If the ``tesseract`` executable is
    missing, :class:`OCRUnavailableError` is raised with an actionable message
    instead of returning empty/placeholder text.  Tests inject ``module_loader``
    to provide a deterministic fake and avoid requiring the binary.
    """

    def __init__(
        self,
        *,
        language: str = "eng",
        config: str = "",
        tesseract_cmd: str | None = None,
        timeout: int | None = 30,
        module_loader: TesseractLoader | None = None,
    ) -> None:
        self.language = language
        self.config = config
        self.tesseract_cmd = tesseract_cmd
        self.timeout = timeout
        self._module_loader = module_loader or _load_tesseract_module
        self._module: Any = None
        self._checked = False

    def is_available(self) -> bool:
        """Return True when the engine can be initialised (no exception)."""
        try:
            self._ensure_module()
        except OCRUnavailableError:
            return False
        return True

    def _ensure_module(self) -> Any:
        if self._checked:
            return self._module

        module = self._module_loader()
        if self.tesseract_cmd:
            # ``pytesseract`` exposes the binary path via its module attribute.
            module.pytesseract.tesseract_cmd = self.tesseract_cmd
        try:
            module.get_tesseract_version()
        except Exception as exc:
            raise OCRUnavailableError(
                "The Tesseract OCR binary is not available. Install Tesseract "
                "and ensure it is on PATH (or set TESSERACT_CMD)."
            ) from exc

        self._module = module
        self._checked = True
        return module

    def extract_text(
        self,
        image: bytes,
        *,
        page_number: int | None = None,
        mime_type: str = "image/png",
    ) -> OCRResult:
        if not image:
            raise OCRProcessingError("OCR image is empty")

        module = self._ensure_module()
        decoded = _decode_image(image)

        kwargs: dict[str, Any] = {
            "lang": self.language,
            "config": self.config,
            "output_type": module.Output.DICT,
        }
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout
        try:
            data = module.image_to_data(decoded, **kwargs)
        except Exception as exc:
            logger.warning(
                "tesseract_ocr_failed",
                page_number=page_number,
                mime_type=mime_type,
                error=str(exc),
            )
            raise OCRProcessingError(f"Tesseract OCR failed: {exc}") from exc

        text = _assemble_tesseract_text(data)
        scores = _confidence_scores(data)
        confidence = (
            min(1.0, max(0.0, statistics.fmean(scores) / 100.0))
            if scores
            else None
        )
        logger.info(
            "tesseract_ocr_completed",
            page_number=page_number,
            characters=len(text),
            confidence=confidence,
        )
        return OCRResult(
            text=text,
            confidence=confidence,
            metadata={
                "engine": "tesseract",
                "language": self.language,
                "page_number": page_number,
                "mime_type": mime_type,
                "word_count": len([word for word in text.split() if word]),
            },
        )


__all__ = [
    "OCRProcessingError",
    "OCRProvider",
    "OCRResult",
    "OCRUnavailableError",
    "TesseractOCRProvider",
]
