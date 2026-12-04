"""Text normalisation for parsed document content (T036).

The normaliser is deliberately conservative: it removes extraction artefacts
(encoding glitches, zero-width characters, CRLF line endings, duplicated
whitespace) while preserving the actual content and paragraph structure.

It does **not** chunk, enrich metadata, or generate embeddings.
"""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_CHARS = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_WHITESPACE_RE = re.compile(r"[^\S\n]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HYPHENATED_LINE_BREAK_RE = re.compile(r"(?<=[A-Za-z])[-\u00ad]\n(?=[A-Za-z])")
_SPACE_BEFORE_PUNCTUATION_RE = re.compile(r"\s+([,.;:!?%)\]])")
_SPACE_AFTER_OPENING_RE = re.compile(r"([(\[])\s+")

# Common typographic characters folded to their ASCII equivalents.  This keeps
# keyword search predictable without destroying the words themselves.
_PUNCTUATION_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def normalize_text(
    text: str | None,
    *,
    normalize_unicode: bool = True,
    normalize_punctuation: bool = True,
    dehyphenate: bool = True,
    preserve_paragraphs: bool = True,
) -> str:
    """Return a cleaned, deterministic representation of ``text``.

    Steps:
        1. normalise CRLF/CR line endings;
        2. strip zero-width and non-printable control characters;
        3. apply Unicode NFKC normalisation;
        4. fold common typographic punctuation when requested;
        5. re-join words split by a line-break hyphen;
        6. collapse horizontal whitespace and trim each line;
        7. collapse runs of blank lines to a single blank line.

    Args:
        text: Raw extracted text. ``None`` is treated as an empty string.
        normalize_unicode: Apply NFKC (ligatures, full-width characters, NBSP).
        normalize_punctuation: Fold curly quotes/dashes/ellipsis to ASCII.
        dehyphenate: Join ``exam-\\nple`` into ``example``.
        preserve_paragraphs: Keep a single blank line between paragraphs;
            when ``False`` all line breaks become spaces.

    Returns:
        Normalised text with no leading/trailing whitespace.
    """
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.translate(_ZERO_WIDTH_CHARS)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)

    if normalize_unicode:
        cleaned = unicodedata.normalize("NFKC", cleaned)
    if normalize_punctuation:
        cleaned = cleaned.translate(_PUNCTUATION_MAP)
    if dehyphenate:
        cleaned = _HYPHENATED_LINE_BREAK_RE.sub("", cleaned)

    lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = _HORIZONTAL_WHITESPACE_RE.sub(" ", raw_line).strip()
        line = _SPACE_BEFORE_PUNCTUATION_RE.sub(r"\1", line)
        line = _SPACE_AFTER_OPENING_RE.sub(r"\1", line)
        lines.append(line)

    if not preserve_paragraphs:
        return " ".join(line for line in lines if line)

    joined = "\n".join(lines)
    joined = _BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def normalize_heading(text: str | None) -> str | None:
    """Normalise a heading into a single line, or ``None`` when empty."""
    if text is None:
        return None
    heading = normalize_text(text, preserve_paragraphs=False)
    return heading or None


def normalize_chunk_text(text: str | None) -> str:
    """Normalise text intended for a retrieval chunk (paragraph-aware)."""
    return normalize_text(text, preserve_paragraphs=True)


def estimate_token_count(text: str | None) -> int:
    """Estimate token count using whitespace/punctuation word boundaries.

    This is intentionally model-agnostic and cheap.  Embedding/LLM providers
    may replace it with their own tokenizer at a later stage.
    """
    if not text:
        return 0
    return len(re.findall(r"\w+|[^\w\s]", text))


__all__ = [
    "estimate_token_count",
    "normalize_chunk_text",
    "normalize_heading",
    "normalize_text",
]
