"""Retrieval-Augmented Generation primitives.

This package contains the document-side RAG pipeline used by the worker:

- :mod:`app.rag.parser`            — PDF text/structure extraction (T035)
- :mod:`app.rag.text_normalizer`   — encoding/whitespace normalisation (T036)
- :mod:`app.rag.chunker`           — parent sections + child chunks (T037)
- :mod:`app.rag.metadata`          — chunk metadata enrichment (T038)
- :mod:`app.rag.embedding_provider`— embedding abstraction + BAAI provider
  (T039/T040)
- :mod:`app.rag.persistence`       — page/section/chunk/embedding persistence
  (T041)
- :mod:`app.rag.ocr`               — OCR protocol + Tesseract provider (T035,
  T043)
- :mod:`app.rag.retriever`         — semantic + keyword retrieval (T048)
- :mod:`app.rag.hybrid_ranker`     — Reciprocal Rank Fusion (T049)
- :mod:`app.rag.prompt_builder`    — grounded prompt construction (T050)
- :mod:`app.rag.citation_builder`  — deterministic source citations (T050)
- :mod:`app.rag.llm_provider`      — LLM abstraction + Gemini provider (T051)

Importing this package intentionally has no side effects so that lightweight
consumers (API import path, tests) do not pay the PyMuPDF import cost.
"""
