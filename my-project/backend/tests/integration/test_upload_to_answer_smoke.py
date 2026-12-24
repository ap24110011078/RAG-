"""Upload-to-answer smoke test (T078).

Mocked integration smoke test (no real Postgres/Redis/Gemini/Celery worker):
- uses SQLite + FakeAsyncSession from conftest
- uses LocalStorage temp dir
- uses deterministic embedding provider + stub LLM
- runs ingestion pipeline function directly (worker core) instead of a real Celery worker
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import fitz  # PyMuPDF
import pytest
from httpx import AsyncClient

from app.api.chat import get_chat_embedding_provider, get_chat_llm_provider
from app.db.models import DocumentStatus
from app.rag.parser import PDFParser
from tests.fake_providers import DeterministicEmbeddingProvider, StubLLMProvider
from tests.helpers import reload_document

WORKER_ROOT = Path(__file__).resolve().parents[3] / "worker"
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

from tasks.document_processing import process_document_async  # noqa: E402


def _pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_upload_to_answer_smoke_mocked_integration(
    client: AsyncClient,
    infra,
    make_user,
    auth_headers,
    db_session,
) -> None:
    owner = await make_user("smoke-owner@example.com")
    other = await make_user("smoke-other@example.com")
    headers = auth_headers(owner)

    # Upload (real API route + service + DB + local storage; Celery send is mocked by conftest)
    pdf = _pdf_bytes("Acme policy states the refund window is 30 days.")
    resp = await client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("policy.pdf", pdf, "application/pdf")},
    )
    assert resp.status_code == 201
    payload = resp.json()
    doc_id = uuid.UUID(payload["id"])
    assert payload["status"] in {"UPLOADED", "PROCESSING"}

    # Process document via ingestion core (mocked integration; no real worker/Redis)
    embedder = DeterministicEmbeddingProvider()
    result = await process_document_async(
        doc_id,
        db=db_session,
        storage=infra.storage,
        parser=PDFParser(ocr_provider=None),
        embedding_provider=embedder,
    )
    assert result["status"] == "APPROVED"

    stored = reload_document(infra, doc_id)
    assert stored is not None
    assert stored.status == DocumentStatus.APPROVED

    # Ask question through real chat endpoint with deterministic providers
    from app import app

    app.dependency_overrides[get_chat_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_chat_llm_provider] = lambda: StubLLMProvider(
        answer="The refund window is 30 days. [1]"
    )
    try:
        chat = await client.post(
            "/api/chat/query",
            headers=headers,
            json={"query": "What is the refund window?", "document_ids": [str(doc_id)]},
        )

        assert chat.status_code == 200
        body = chat.json()
        assert "30 days" in body["answer"]
        assert body["citations"]
        assert body["citations"][0]["document_id"] == str(doc_id)
        assert body["retrieval"]["evidence_count"] >= 1

        # Authorization/scope: other user cannot access owner's document or chat against it
        other_headers = auth_headers(other)
        denied = await client.get(f"/api/documents/{doc_id}", headers=other_headers)
        assert denied.status_code in {403, 404}

        denied_chat = await client.post(
            "/api/chat/query",
            headers=other_headers,
            json={"query": "What is the refund window?", "document_ids": [str(doc_id)]},
        )
        assert denied_chat.status_code == 200
        denied_body = denied_chat.json()
        # Must not leak answer/citations from another user's scoped doc
        assert denied_body["citations"] == [] or "could not find" in denied_body["answer"].lower()
    finally:
        app.dependency_overrides.pop(get_chat_embedding_provider, None)
        app.dependency_overrides.pop(get_chat_llm_provider, None)
