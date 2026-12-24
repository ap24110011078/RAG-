"""T067 — evaluation pipeline integration tests.

These tests exercise the complete path for an evaluation case:

    case definition → retrieval + grounded generation → metric scoring →
    persisted ``EvaluationCase.last_*`` result → Celery task summary.

They run against the throwaway SQLite database and ``FakeAsyncSession`` from
``tests/conftest.py`` with deterministic embeddings and stub LLM providers.
No real PostgreSQL/pgvector, Redis, Celery worker, model download or Gemini
key is used; those are explicitly out of scope for this hermetic suite.
"""

from __future__ import annotations

import copy
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from app.db.models import Document, DocumentChunk, DocumentStatus, EvaluationCase, EvaluationRun, User
from app.rag.llm_provider import LLMProviderError
from app.services.evaluation_service import EvaluationService, evaluate_case
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.fake_providers import DeterministicEmbeddingProvider, StubLLMProvider
from tests.fixtures.evaluation_cases import (
    DOCUMENT_CORPUS,
    EVALUATION_CASES,
    OTHER_USER_ID,
    OWNER_USER_ID,
    get_case,
)

_WORKER_ROOT = Path(__file__).resolve().parents[3] / "worker"
if str(_WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKER_ROOT))

from tasks.run_evaluation import (  # noqa: E402
    EVALUATION_TASK_NAME,
    run_evaluation_async,
)


def _answer_for(case: dict[str, Any]) -> str:
    if case["expect_no_evidence"]:
        return "I could not find an answer in the provided documents."
    return f"Answer: {'; '.join(case['expected_answer_contains'])} [1]."


@pytest.fixture
def embedder() -> DeterministicEmbeddingProvider:
    return DeterministicEmbeddingProvider()


@pytest.fixture
def seeded(infra: _TestInfrastructure, embedder: DeterministicEmbeddingProvider) -> None:
    """Seed both users, their corpus chunks and persisted evaluation cases."""
    owners = {
        OWNER_USER_ID: uuid.UUID(OWNER_USER_ID),
        OTHER_USER_ID: uuid.UUID(OTHER_USER_ID),
    }
    session = infra.session_factory()
    try:
        for stable_id, user_id in owners.items():
            session.add(
                User(
                    id=user_id,
                    email=f"{stable_id}@example.com",
                    password_hash="not-a-real-hash",
                )
            )
        for filename, spec in DOCUMENT_CORPUS.items():
            document = Document(
                owner_id=owners[spec["owner"]],
                filename=filename,
                content_hash=uuid.uuid5(uuid.NAMESPACE_URL, filename).hex,
                storage_path=f"documents/{filename}",
                mime_type="application/pdf",
                file_size_bytes=128,
                status=DocumentStatus.APPROVED,
                uploaded_at=datetime.now(UTC),
                deleted_at=datetime.now(UTC) if spec.get("deleted") else None,
            )
            session.add(document)
            session.flush()
            for order, chunk in enumerate(spec["chunks"]):
                session.add(
                    DocumentChunk(
                        document_id=document.id,
                        chunk_text=chunk["text"],
                        chunk_order=order,
                        page_number=chunk["page"],
                        heading=chunk["heading"],
                        filename=filename,
                        document_type="pdf",
                        chunk_metadata={"evaluation_fixture": True},
                        embedding=embedder.embed_query(chunk["text"]),
                        embedding_model=embedder.model_name,
                    )
                )
        for case in EVALUATION_CASES:
            session.add(
                EvaluationCase(
                    name=case["name"],
                    query=case["query"],
                    expected_answer="; ".join(case["expected_answer_contains"]),
                    document_scope=None,
                    tags=list(case["tags"]),
                )
            )
        session.commit()
    finally:
        session.close()


def _stored_case(infra: _TestInfrastructure, name: str) -> EvaluationCase | None:
    session = infra.session_factory()
    try:
        row = session.scalar(select(EvaluationCase).where(EvaluationCase.name == name))
        if row is not None:
            session.expunge(row)
        return row
    finally:
        session.close()


@pytest.mark.asyncio
async def test_evaluation_case_pipeline_persists_structured_metrics(
    infra: _TestInfrastructure,
    seeded: None,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    case = copy.deepcopy(get_case("revenue_growth_2024"))
    result = await evaluate_case(
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=embedder,
        llm_provider=StubLLMProvider(answer=_answer_for(case)),
    )

    assert result["case_name"] == case["name"]
    assert result["status"] == "PASSED", result["details"]
    assert result["score"] == 1.0
    for value in result["metrics"].values():
        assert value == 1.0
    assert set(result["details"]["citation_filenames"]) == {"annual_report.pdf"}

    row = _stored_case(infra, case["name"])
    assert row is not None
    assert row.last_status == "PASSED"
    assert row.last_score == 1.0
    assert row.last_run_at is not None
    assert row.last_run_details["metrics"] == result["metrics"]
    assert row.last_run_details["details"]["matched_phrases"] == [
        "15 percent",
        "12 million",
    ]


@pytest.mark.asyncio
async def test_evaluation_dataset_runs_every_case_and_persists_all_results(
    infra: _TestInfrastructure,
    seeded: None,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    cases = copy.deepcopy(EVALUATION_CASES)
    answers = {case["query"]: _answer_for(case) for case in cases}

    class DatasetLLM(StubLLMProvider):
        async def generate(self, prompt: str, *, system_instruction: str | None = None) -> Any:
            from app.rag.llm_provider import LLMResponse

            answer = next(
                (value for query, value in answers.items() if query in prompt),
                "I could not find an answer in the provided documents.",
            )
            return LLMResponse(
                text=answer,
                provider=self.provider_name,
                model=self.model_name,
                usage={},
                finish_reason="STOP",
            )

    results = await EvaluationService(
        embedding_provider=embedder, llm_provider=DatasetLLM()
    ).evaluate_dataset(db_session, cases)

    assert len(results) == len(cases)
    assert all(result["status"] == "PASSED" for result in results), [
        (result["case_name"], result["details"]) for result in results
    ]
    for case in cases:
        row = _stored_case(infra, case["name"])
        assert row is not None
        assert row.last_status == "PASSED"
        assert set(row.last_run_details["metrics"]) == {
            "retrieval_relevance",
            "answer_grounding",
            "citation_correctness",
        }


@pytest.mark.asyncio
async def test_worker_task_returns_summary_and_respects_authorization(
    infra: _TestInfrastructure,
    seeded: None,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    cases = copy.deepcopy(EVALUATION_CASES)
    answers = {case["query"]: _answer_for(case) for case in cases}
    cross_user = get_case("cross_user_private_salary")

    class DatasetLLM(StubLLMProvider):
        async def generate(self, prompt: str, *, system_instruction: str | None = None) -> Any:
            from app.rag.llm_provider import LLMResponse

            answer = next(
                (value for query, value in answers.items() if query in prompt),
                "I could not find an answer in the provided documents.",
            )
            return LLMResponse(
                text=answer,
                provider=self.provider_name,
                model=self.model_name,
                usage={},
                finish_reason="STOP",
            )

    summary = await run_evaluation_async(
        cases,
        task_id="eval-task-1",
        db=db_session,
        embedding_provider=embedder,
        llm_provider=DatasetLLM(),
    )

    assert EVALUATION_TASK_NAME == "tasks.run_evaluation.run_evaluation"
    assert summary["task_id"] == "eval-task-1"
    assert summary["dataset_size"] == len(cases)
    assert summary["passed"] == len(cases)
    assert summary["failed"] == 0
    assert summary["errored"] == 0
    assert summary["average_score"] == 1.0
    cross_user_result = next(
        item for item in summary["results"] if item["case_name"] == cross_user["name"]
    )
    assert cross_user_result["status"] == "PASSED"
    assert "500000" not in str(cross_user_result["details"])

    # The Celery task itself is registered on the rag_worker app.
    sys.path.insert(0, str(_WORKER_ROOT))
    from celery_worker import celery_app

    assert EVALUATION_TASK_NAME in celery_app.tasks


@pytest.mark.asyncio
async def test_evaluation_failure_is_structured_and_never_leaks_provider_secrets(
    seeded: None,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    case = copy.deepcopy(get_case("revenue_growth_2024"))

    class FailingLLM(StubLLMProvider):
        async def generate(self, prompt: str, *, system_instruction: str | None = None) -> Any:
            raise LLMProviderError("provider failed with sk-SUPER-SECRET-VALUE")

    result = await evaluate_case(
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=embedder,
        llm_provider=FailingLLM(),
    )

    assert result["status"] == "ERROR"
    assert result["score"] == 0.0
    assert set(result["metrics"].values()) == {0.0}
    assert "sk-SUPER-SECRET-VALUE" not in str(result)


@pytest.mark.asyncio
async def test_evaluation_run_rows_are_persisted_and_retrievable(
    infra: _TestInfrastructure,
    seeded: None,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    case = copy.deepcopy(get_case("paid_leave_entitlement"))
    result = await evaluate_case(
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=embedder,
        llm_provider=StubLLMProvider(answer=_answer_for(case)),
    )

    assert result["status"] == "PASSED"
    assert result["run_id"]
    assert result["run_at"]
    assert result["evaluation_case_id"]

    session = infra.session_factory()
    try:
        runs = list(
            session.scalars(
                select(EvaluationRun).where(EvaluationRun.case_name == case["name"])
            ).all()
        )
        assert len(runs) == 1
        run = runs[0]
        assert run.status == "PASSED"
        assert run.score == 1.0
        assert run.metrics["answer_grounding"] == 1.0
        assert run.details["expected_source"] == "leave_policy.pdf"
        assert run.evaluation_case_id is not None
        assert run.created_at is not None
    finally:
        session.close()


@pytest.mark.asyncio
async def test_evaluation_persistence_failure_does_not_break_result(
    seeded: None,
    db_session: Any,
    embedder: DeterministicEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = copy.deepcopy(get_case("operating_expenses_2024"))

    async def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(db_session, "commit", boom)

    result = await evaluate_case(
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=embedder,
        llm_provider=StubLLMProvider(answer=_answer_for(case)),
    )

    assert result["case_name"] == case["name"]
    assert result["status"] == "PASSED"
    assert result["score"] == 1.0
    assert "run_id" not in result
