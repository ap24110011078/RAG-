"""Unit tests for the Tesseract OCR provider (T043).

The Tesseract binary is never invoked: a deterministic fake PyTesseract module
is injected through ``module_loader``.  These tests verify the OCR contract,
missing-binary handling, and that no placeholder text is fabricated.
"""

from __future__ import annotations

import io
from typing import Any

import pytest
from PIL import Image

from app.rag.ocr import (
    OCRProcessingError,
    OCRProvider,
    OCRResult,
    OCRUnavailableError,
    TesseractOCRProvider,
)


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


class FakeOutput:
    DICT = "dict"


class FakeTesseract:
    """Minimal PyTesseract stand-in returning fixed OCR data."""

    Output = FakeOutput

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.version_calls = 0

    def get_tesseract_version(self) -> str:
        self.version_calls += 1
        return "5.3.0"

    def image_to_data(self, image: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {
            "text": ["Hello", "world", "", "Second", "line"],
            "conf": ["95", "90", "-1", "80", "70"],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [1, 1, 1, 2, 2],
        }


def test_ocr_result_validates_confidence() -> None:
    assert OCRResult(text="ok", confidence=0.5).confidence == 0.5
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        OCRResult(text="ok", confidence=1.5)


def test_tesseract_provider_satisfies_protocol() -> None:
    assert isinstance(TesseractOCRProvider(), OCRProvider)


def test_tesseract_provider_extracts_text_and_confidence() -> None:
    fake = FakeTesseract()
    provider = TesseractOCRProvider(module_loader=lambda: fake, language="eng")

    result = provider.extract_text(_png_bytes(), page_number=2)

    assert result.text == "Hello world\nSecond line"
    assert result.confidence == pytest.approx(0.8375)
    assert result.metadata["engine"] == "tesseract"
    assert result.metadata["page_number"] == 2
    assert result.metadata["word_count"] == 4
    assert fake.version_calls == 1, "engine probing should be cached"
    assert fake.calls[0]["lang"] == "eng"
    assert fake.calls[0]["timeout"] == 30
    assert fake.calls[0]["output_type"] == FakeOutput.DICT


def test_tesseract_provider_returns_empty_text_when_no_words() -> None:
    class EmptyTesseract(FakeTesseract):
        def image_to_data(self, image: Any, **kwargs: Any) -> dict[str, Any]:
            return {"text": [], "conf": []}

    provider = TesseractOCRProvider(module_loader=EmptyTesseract)

    result = provider.extract_text(_png_bytes())

    assert result.text == ""
    assert result.confidence is None


def test_tesseract_provider_reports_missing_binary() -> None:
    class MissingBinary(FakeTesseract):
        def get_tesseract_version(self) -> str:
            raise FileNotFoundError("tesseract not found")

    provider = TesseractOCRProvider(module_loader=MissingBinary)

    assert provider.is_available() is False
    with pytest.raises(OCRUnavailableError, match="Tesseract OCR binary"):
        provider.extract_text(_png_bytes())


def test_tesseract_provider_reports_missing_python_package() -> None:
    def loader() -> Any:
        raise OCRUnavailableError("pytesseract is not installed")

    provider = TesseractOCRProvider(module_loader=loader)

    with pytest.raises(OCRUnavailableError, match="not installed"):
        provider.extract_text(_png_bytes())


def test_tesseract_provider_rejects_empty_image() -> None:
    provider = TesseractOCRProvider(module_loader=FakeTesseract)

    with pytest.raises(OCRProcessingError, match="empty"):
        provider.extract_text(b"")


def test_tesseract_provider_rejects_undecodable_image() -> None:
    provider = TesseractOCRProvider(module_loader=FakeTesseract)

    with pytest.raises(OCRProcessingError, match="decode"):
        provider.extract_text(b"not-an-image")


def test_tesseract_provider_wraps_inference_failures() -> None:
    class Exploding(FakeTesseract):
        def image_to_data(self, image: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("tesseract crashed")

    provider = TesseractOCRProvider(module_loader=Exploding)

    with pytest.raises(OCRProcessingError, match="Tesseract OCR failed"):
        provider.extract_text(_png_bytes())


def test_tesseract_provider_honours_custom_binary_path() -> None:
    fake = FakeTesseract()

    class FakePyTesseract:
        tesseract_cmd = ""

    fake.pytesseract = FakePyTesseract()  # type: ignore[attr-defined]

    provider = TesseractOCRProvider(
        module_loader=lambda: fake,
        tesseract_cmd="C:/Program Files/Tesseract/tesseract.exe",
    )
    provider.extract_text(_png_bytes())

    assert fake.pytesseract.tesseract_cmd.endswith("tesseract.exe")  # type: ignore[attr-defined]
