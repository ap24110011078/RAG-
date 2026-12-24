"""Focused T073 tests proving runtime metric emission and metric-failure safety.

These tests exercise real service/pipeline code with local in-memory doubles;
no Prometheus exposition endpoint, Redis, Celery worker or external provider is
required.  Only metric collectors are isolated/replaced, so instrumentation is
verified without duplicating it.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from prometheus_client import CollectorRegistry, Counter, Histogram

from app.core import metrics
from app.db.models import DocumentStatus
from app.rag.hybrid_ranker import RankedChunk
from app.rag.llm_provider import LLMResponse
from app.rag.retriever import RetrievedChunk
from app.services.chat_service import ChatService
from app.services.evaluation_service import evaluate_case
from tests.fake_providers import DeterministicEmbeddingProvider, StubLLMProvider
from tests.fixtures.evaluation_cases import OWNER_USER_ID, get_case
from tests.helpers import persist_document

_WORKER_ROOT = Path(__file__).resolve().parents[3] / "worker"
if str(_WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKER_ROOT))

from tasks import document_processing as worker_pipeline  # noqa: E402


class _FakeRetriever:
    def __init__(self, *, with_evidence: bool) -> None:
        self._with_evidence = with_evidence

    async def retrieve_all(self, query: str, *, filters: Any, top_k: int) -> Any:
        chunk = RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            filename="doc.pdf",
            page_number=1,
            heading="H",
            chunk_text="Revenue grew 15 percent to 12 million.",
            metadata={},
            score=0.9,
            source="semantic",
        )
        ranked = (
            [RankedChunk(chunk=chunk, score=1.0, sources=("semantic",))]
            if self._with_evidence
            else []
        )
        return ([chunk] if ranked else []), ([] if ranked else [])


def _isolated_document_metrics(monkeypatch: Any) -> CollectorRegistry:
    registry = CollectorRegistry()
    duration = Histogram(
        "document_processing_duration_seconds_t",
        "t",
        ["status"],
        registry=registry,
        buckets=metrics.TASK_DURATION_BUCKETS,
    )
    failures = Counter("document_processing_failures_total_t", "t", registry=registry)
    monkeypatch.setattr(metrics, "DOCUMENT_PROCESSING_DURATION_SECONDS", duration)
    monkeypatch.setattr(metrics, "DOCUMENT_PROCESSING_FAILURES_TOTAL", failures)
    monkeypatch.setattr(
        worker_pipeline,
        "observe_document_processing",
        metrics.observe_document_processing,
    )
    return registry


def _sample(registry: CollectorRegistry, name: str, labels: dict[str, str] | None = None) -> float:
    value = registry.get_sample_value(name, labels or {})
    return 0.0 if value is None else float(value)


def _build_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Quarterly Report", fontsize=20)
    page.insert_text(
        (72, 110),
        "Revenue grew across all regions while operating costs remained stable.",
        fontsize=10,
    )
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.mark.asyncio
async def test_chat_service_records_retrieval_latency(db_session: Any, monkeypatch: Any) -> None:
    calls: list[tuple[str, float]] = []

    def fake_observe(operation: str, duration_seconds: float) -> None:
        calls.append((operation, duration_seconds))

    monkeypatch.setattr("app.services.chat_service.observe_retrieval_latency", fake_observe)
    service = ChatService(
        embedding_provider=DeterministicEmbeddingProvider(),
        llm_provider=StubLLMProvider(answer="Grounded answer [1]."),
        retriever=_FakeRetriever(with_evidence=False),
    )

    answer = await service.generate_answer(
        db_session,
        user_id=uuid.uuid4(),
        query="What is revenue?",
    )

    assert answer.answer
    assert len(calls) == 1
    assert calls[0][0] == "chat_retrieval"
    assert calls[0][1] >= 0.0


@pytest.mark.asyncio
async def test_chat_service_metric_failure_does_not_break_answer(
    db_session: Any,
    monkeypatch: Any,
) -> None:
    def boom(operation: str, duration_seconds: float) -> None:
        raise RuntimeError("metrics backend unavailable")

    monkeypatch.setattr("app.services.chat_service.observe_retrieval_latency", boom)
    service = ChatService(
        embedding_provider=DeterministicEmbeddingProvider(),
        llm_provider=StubLLMProvider(answer="Grounded answer [1]."),
        retriever=_FakeRetriever(with_evidence=False),
    )

    answer = await service.generate_answer(
        db_session,
        user_id=uuid.uuid4(),
        query="What is revenue?",
    )

    assert answer.answer == "I could not find an answer in the provided documents."
    assert answer.citations == ()


@pytest.mark.asyncio
async def test_document_pipeline_records_duration_on_success_and_failure(
    infra: Any,
    make_user: Any,
    db_session: Any,
    monkeypatch: Any,
) -> None:
    registry = _isolated_document_metrics(monkeypatch)
    user = await make_user()

    approved = persist_document(
        infra,
        user.id,
        filename="approved.pdf",
        status=DocumentStatus.UPLOADED,
    )
    infra.storage.save(approved.storage_path, _build_pdf())
    approved_result = await worker_pipeline.process_document_async(
        approved.id,
        db=db_session,
        storage=infra.storage,
        parser=None,
        embedding_provider=DeterministicEmbeddingProvider(),
    )
    assert approved_result["status"] == "APPROVED"
    assert _sample(
        registry,
        "document_processing_duration_seconds_t_count",
        {"status": "approved"},
    ) == 1.0
    assert _sample(registry, "document_processing_failures_total_t_total") == 0.0

    failed = persist_document(
        infra,
        user.id,
        filename="broken.pdf",
        status=DocumentStatus.UPLOADED,
    )
    infra.storage.save(failed.storage_path, b"not a pdf")
    failed_result = await worker_pipeline.process_document_async(
        failed.id,
        db=db_session,
        storage=infra.storage,
        parser=None,
        embedding_provider=DeterministicEmbeddingProvider(),
    )
    assert failed_result["status"] == "FAILED"
    assert _sample(
        registry,
        "document_processing_duration_seconds_t_count",
        {"status": "failed"},
    ) == 1.0
    assert _sample(registry, "document_processing_failures_total_t_total") == 1.0
    assert set(metrics.DOCUMENT_PROCESSING_DURATION_SECONDS._labelnames) == {"status"}


@pytest.mark.asyncio
async def test_document_pipeline_metric_failure_does_not_break_terminal_state(
    infra: Any,
    make_user: Any,
    db_session: Any,
    monkeypatch: Any,
) -> None:
    def boom(status: str, duration_seconds: float) -> None:
        raise RuntimeError("metrics backend unavailable")

    monkeypatch.setattr(worker_pipeline, "observe_document_processing", boom)
    user = await make_user()
    document = persist_document(infra, user.id, status=DocumentStatus.UPLOADED)
    infra.storage.save(document.storage_path, b"not a pdf")

    result = await worker_pipeline.process_document_async(
        document.id,
        db=db_session,
        storage=infra.storage,
        parser=None,
        embedding_provider=DeterministicEmbeddingProvider(),
    )

    assert result["status"] == "FAILED"
    assert reload_status(infra, document.id) == DocumentStatus.FAILED


def reload_status(infra: Any, document_id: uuid.UUID) -> DocumentStatus | None:
    session = infra.session_factory()
    try:
        from app.db.models import Document

        row = session.get(Document, document_id)
        return DocumentStatus(str(row.status)) if row is not None else None
    finally:
        session.close()


@pytest.mark.asyncio
async def test_evaluation_records_outcome_metric(
    db_session: Any,
    monkeypatch: Any,
) -> None:
    registry = CollectorRegistry()
    cases_total = Counter("evaluation_cases_total_t", "t", ["status"], registry=registry)
    score = Histogram(
        "evaluation_case_score_t",
        "t",
        registry=registry,
        buckets=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    monkeypatch.setattr(metrics, "EVALUATION_CASES_TOTAL", cases_total)
    monkeypatch.setattr(metrics, "EVALUATION_SCORE", score)
    monkeypatch.setattr(
        "app.services.evaluation_service.record_evaluation_result",
        metrics.record_evaluation_result,
    )

    case = get_case("unsupported_pet_insurance")
    result = await evaluate_case(
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=DeterministicEmbeddingProvider(),
        llm_provider=StubLLMProvider(
            answer="I could not find an answer in the provided documents."
        ),
    )

    assert result["status"] == "PASSED"
    assert _sample(
        registry,
        "evaluation_cases_total_t_total",
        {"status": "PASSED"},
    ) == 1.0
    assert _sample(registry, "evaluation_case_score_t_count") == 1.0
    assert set(cases_total._labelnames) == {"status"}


@pytest.mark.asyncio
async def test_evaluation_records_error_outcome_metric(
    db_session: Any,
    monkeypatch: Any,
) -> None:
    registry = CollectorRegistry()
    cases_total = Counter("evaluation_cases_total_t", "t", ["status"], registry=registry)
    score = Histogram("evaluation_case_score_t", "t", registry=registry)
    monkeypatch.setattr(metrics, "EVALUATION_CASES_TOTAL", cases_total)
    monkeypatch.setattr(metrics, "EVALUATION_SCORE", score)
    monkeypatch.setattr(
        "app.services.evaluation_service.record_evaluation_result",
        metrics.record_evaluation_result,
    )

    async def failing_generate(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("provider offline")

    from app.services import evaluation_service

    monkeypatch.setattr(
        evaluation_service.chat_service,
        "generate_answer",
        failing_generate,
    )

    case = get_case("revenue_growth_2024")
    result = await evaluate_case(
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=DeterministicEmbeddingProvider(),
        llm_provider=StubLLMProvider(),
    )

    assert result["status"] == "ERROR"
    assert _sample(
        registry,
        "evaluation_cases_total_t_total",
        {"status": "ERROR"},
    ) == 1.0
