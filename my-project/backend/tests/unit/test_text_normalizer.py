"""Unit tests for text normalisation (T036)."""

from __future__ import annotations

from app.rag.text_normalizer import (
    estimate_token_count,
    normalize_chunk_text,
    normalize_heading,
    normalize_text,
)


def test_normalize_text_cleans_line_endings_and_whitespace() -> None:
    raw = "  First line  \r\n\tSecond   line\t\r\n\r\n\r\nThird line  "

    assert normalize_text(raw) == "First line\nSecond line\n\nThird line"


def test_normalize_text_applies_unicode_nfkc() -> None:
    # Ligature and full-width characters are folded by NFKC.
    assert normalize_text("e\ufb03cient ＡＢＣ") == "efficient ABC"


def test_normalize_text_removes_zero_width_and_control_chars() -> None:
    raw = "sen\u200btence\x00 with\u200d invisible\u2060 chars\x07"

    assert normalize_text(raw) == "sentence with invisible chars"


def test_normalize_text_dehyphenates_line_breaks() -> None:
    assert normalize_text("inter-\nnational agree-\nment") == (
        "international agreement"
    )


def test_normalize_text_folds_typographic_punctuation() -> None:
    raw = "\u201cQuoted\u201d \u2018text\u2019 \u2014 value\u2026"

    assert normalize_text(raw) == '"Quoted" \'text\' - value...'


def test_normalize_text_can_flatten_paragraphs() -> None:
    raw = "First paragraph.\n\nSecond paragraph."

    assert normalize_text(raw, preserve_paragraphs=False) == (
        "First paragraph. Second paragraph."
    )


def test_normalize_text_handles_none_and_blank_input() -> None:
    assert normalize_text(None) == ""
    assert normalize_text("") == ""
    assert normalize_text("   \n\t ") == ""


def test_normalize_heading_returns_single_line_or_none() -> None:
    assert normalize_heading("  Quarterly\n  Results  ") == "Quarterly Results"
    assert normalize_heading("   ") is None
    assert normalize_heading(None) is None


def test_normalize_chunk_text_preserves_paragraph_breaks() -> None:
    assert normalize_chunk_text("A\r\n\r\nB") == "A\n\nB"


def test_estimate_token_count_counts_words_and_punctuation() -> None:
    assert estimate_token_count("Hello, world!") == 4
    assert estimate_token_count("") == 0
    assert estimate_token_count(None) == 0
