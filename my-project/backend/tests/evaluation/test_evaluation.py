"""Focused evaluation tests (T066/T069).

The dataset is plain, deterministic data; the service under test is exercised
against the throwaway SQLite database from ``tests/conftest.py``.  Providers
are injected explicitly from ``tests/fake_providers.py``, so no configured
Gemini client, embedding download, Redis, or Celery task is involved.

The helper API (``app.services.evaluation_service``) is exercised directly.
Fixture-contract tests validate the dataset shape; service-contract tests
assert the structured, deterministic result API introduced in T068.
"""

from __future__ import annotations

import copy
import inspect
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from app.db.models import Document, DocumentChunk, DocumentStatus, User
from app.rag.llm_provider import LLMResponse
from app.rag.prompt_builder import NO_EVIDENCE_ANSWER
from tests.conftest import TestInfrastructure as _TestInfrastructure
from tests.fake_providers import DeterministicEmbeddingProvider, StubLLMProvider
from tests.fixtures.evaluation_cases import (
    CASE_SCHEMA_KEYS,
    DOCUMENT_CORPUS,
    EVALUATION_CASES,
    NO_EVIDENCE_PHRASE,
    OTHER_USER_ID,
    OWNER_USER_ID,
    get_case,
    make_case,
)

_EvaluationService = tuple[Callable[..., Any], Callable[..., Any]]


# --------------------------------------------------------------------------- #
# Deterministic provider doubles and corpus seeding                           #
# --------------------------------------------------------------------------- #


class _AnsweringLLM(StubLLMProvider):
    """StubLLMProvider returning the expected answer for each dataset query.

    ``evaluate_dataset`` runs many cases with one injected provider, so this
    subclass selects the deterministic answer matching the prompt's question.
    ``evaluate_case`` tests use a plain ``StubLLMProvider(answer=...)``.
    """

    def __init__(self, answers: dict[str, str]) -> None:
        super().__init__(answer=NO_EVIDENCE_ANSWER)
        self._answers = answers

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
    ) -> LLMResponse:
        self.calls.append((prompt, system_instruction))
        answer = next(
            (value for query, value in self._answers.items() if query in prompt),
            NO_EVIDENCE_ANSWER,
        )
        return LLMResponse(
            text=answer,
            provider=self.provider_name,
            model=self.model_name,
            usage={"promptTokenCount": len(prompt.split())},
            finish_reason="STOP",
        )


def _answer_for_case(case: dict[str, Any]) -> str:
    """Derive a stub answer from semantic expectations, never from a score."""

    if case["expect_no_evidence"]:
        return NO_EVIDENCE_ANSWER
    return f"Answer: {'; '.join(case['expected_answer_contains'])} [1]."


def _expected_answers() -> dict[str, str]:
    answers: dict[str, str] = {}
    for case in EVALUATION_CASES:
        answers[case["query"]] = _answer_for_case(case)
    return answers


def _seed_corpus(
    infra: _TestInfrastructure,
    embedder: DeterministicEmbeddingProvider,
) -> dict[str, uuid.UUID]:
    """Persist the fixture corpus and return filename -> document id."""

    owners = {
        OWNER_USER_ID: uuid.UUID(OWNER_USER_ID),
        OTHER_USER_ID: uuid.UUID(OTHER_USER_ID),
    }
    for stable_id, user_id in owners.items():
        session = infra.session_factory()
        try:
            session.add(
                User(
                    id=user_id,
                    email=f"{stable_id}@example.com",
                    password_hash="not-a-real-hash",
                )
            )
            session.commit()
        finally:
            session.close()

    document_ids: dict[str, uuid.UUID] = {}
    for filename, spec in DOCUMENT_CORPUS.items():
        session = infra.session_factory()
        try:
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
            session.commit()
            document_ids[filename] = document.id
        finally:
            session.close()
    return document_ids


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def embedding_provider() -> DeterministicEmbeddingProvider:
    return DeterministicEmbeddingProvider()


@pytest.fixture
def seeded_corpus(
    infra: _TestInfrastructure,
    embedding_provider: DeterministicEmbeddingProvider,
) -> dict[str, uuid.UUID]:
    return _seed_corpus(infra, embedding_provider)


@pytest.fixture
def answering_llm() -> _AnsweringLLM:
    return _AnsweringLLM(_expected_answers())


@pytest.fixture
def evaluation_service() -> _EvaluationService:
    """Import the T068 helper API from its canonical module."""

    from app.services.evaluation_service import evaluate_case, evaluate_dataset

    return evaluate_case, evaluate_dataset


@pytest.fixture
def evaluation_service_class() -> Any:
    """Import the T068 service class from its canonical module."""

    from app.services.evaluation_service import EvaluationService

    return EvaluationService


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


async def _invoke(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Accept either a sync or async evaluation helper."""

    result = function(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _assert_result_contract(result: Any) -> None:
    assert isinstance(result, dict)
    assert {"case_name", "status", "score", "metrics", "details"} <= result.keys()
    assert isinstance(result["case_name"], str)
    assert result["status"] in {"PASSED", "FAILED", "ERROR"}
    score = result["score"]
    assert isinstance(score, (int, float)) and not isinstance(score, bool)
    assert 0.0 <= float(score) <= 1.0

    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    for key in ("retrieval_relevance", "answer_grounding", "citation_correctness"):
        value = metrics[key]
        assert isinstance(value, (int, float)) and not isinstance(value, bool)
        assert 0.0 <= float(value) <= 1.0
    assert result["details"] is not None


# --------------------------------------------------------------------------- #
# Dataset contract (runs today, independent of the service)                   #
# --------------------------------------------------------------------------- #


def test_evaluation_cases_match_documented_schema() -> None:
    assert EVALUATION_CASES
    names = [case["name"] for case in EVALUATION_CASES]
    assert len(names) == len(set(names))

    for case in EVALUATION_CASES:
        assert set(case) == CASE_SCHEMA_KEYS
        assert isinstance(case["name"], str) and case["name"]
        assert isinstance(case["query"], str) and case["query"].strip()

        scope = case["document_scope"]
        assert scope is None or (
            isinstance(scope, list)
            and scope
            and all(isinstance(item, str) and item for item in scope)
        )
        contains = case["expected_answer_contains"]
        assert isinstance(contains, list) and contains
        assert all(isinstance(item, str) and item for item in contains)
        assert isinstance(case["expect_no_evidence"], bool)
        assert isinstance(case["user_id"], str) and case["user_id"]
        assert isinstance(case["tags"], list) and case["tags"]
        assert all(isinstance(tag, str) and tag for tag in case["tags"])

        if case["expect_no_evidence"]:
            assert case["expected_source"] is None
            assert NO_EVIDENCE_PHRASE in " ".join(contains).lower()
        else:
            assert isinstance(case["expected_source"], str) and case["expected_source"]


def test_dataset_covers_grounding_citation_scope_and_authorization() -> None:
    tags = {tag for case in EVALUATION_CASES for tag in case["tags"]}
    assert {"grounded", "no_evidence", "citation", "scope", "authorization"} <= tags
    assert any(not case["expect_no_evidence"] for case in EVALUATION_CASES)
    assert any(case["expect_no_evidence"] for case in EVALUATION_CASES)
    assert any(case["document_scope"] is not None for case in EVALUATION_CASES)
    assert any(case["document_scope"] is None for case in EVALUATION_CASES)


def test_fixtures_have_no_model_scores_and_are_reproducible() -> None:
    for case in EVALUATION_CASES:
        for key, value in case.items():
            assert "score" not in key.lower(), (case["name"], key)
            # bool is an int subclass: flags are semantics, not model scores.
            assert not isinstance(value, (int, float)) or isinstance(value, bool), (
                case["name"],
                key,
            )

    first = make_case("sample", "A question?", expected_answer_contains=["a"], tags=["t"])
    second = make_case("sample", "A question?", expected_answer_contains=["a"], tags=["t"])
    assert first == second
    assert first is not second
    assert first["expected_answer_contains"] is not second["expected_answer_contains"]


def test_expected_sources_and_scopes_are_backed_by_the_corpus() -> None:
    for case in EVALUATION_CASES:
        for filename in case["document_scope"] or []:
            assert filename in DOCUMENT_CORPUS
        if case["expect_no_evidence"]:
            assert case["expected_source"] is None
            continue

        source = case["expected_source"]
        assert source in DOCUMENT_CORPUS
        evidence = " ".join(chunk["text"] for chunk in DOCUMENT_CORPUS[source]["chunks"])
        for phrase in case["expected_answer_contains"]:
            assert phrase.lower() in evidence.lower(), (case["name"], phrase)


def test_authorization_case_targets_a_foreign_document() -> None:
    case = get_case("cross_user_private_salary")
    assert case["expect_no_evidence"] is True
    assert {"authorization", "isolation"} <= set(case["tags"])
    assert case["user_id"] == OWNER_USER_ID
    assert DOCUMENT_CORPUS["private_notes.pdf"]["owner"] == OTHER_USER_ID


# --------------------------------------------------------------------------- #
# Service contract (specification for the parallel implementation)            #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_evaluate_case_passes_grounded_case(
    db_session: Any,
    seeded_corpus: dict[str, uuid.UUID],
    embedding_provider: DeterministicEmbeddingProvider,
    evaluation_service: _EvaluationService,
) -> None:
    evaluate_case, _ = evaluation_service
    case = copy.deepcopy(get_case("paid_leave_entitlement"))
    llm = StubLLMProvider(answer=_answer_for_case(case))

    result = await _invoke(
        evaluate_case,
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=embedding_provider,
        llm_provider=llm,
    )

    _assert_result_contract(result)
    assert result["case_name"] == case["name"]
    assert result["status"] == "PASSED", result["details"]


@pytest.mark.asyncio
async def test_evaluate_case_recognises_no_evidence_cases(
    db_session: Any,
    seeded_corpus: dict[str, uuid.UUID],
    embedding_provider: DeterministicEmbeddingProvider,
    evaluation_service: _EvaluationService,
) -> None:
    evaluate_case, _ = evaluation_service
    names = (
        "unsupported_pet_insurance",
        "out_of_scope_revenue",
        "deleted_document_exclusion",
    )
    for name in names:
        case = copy.deepcopy(get_case(name))
        llm = StubLLMProvider(answer=_answer_for_case(case))
        result = await _invoke(
            evaluate_case,
            db_session,
            case,
            user_id=OWNER_USER_ID,
            embedding_provider=embedding_provider,
            llm_provider=llm,
        )
        _assert_result_contract(result)
        assert result["status"] == "PASSED", (name, result["details"])


@pytest.mark.asyncio
async def test_evaluate_case_does_not_leak_other_users_evidence(
    db_session: Any,
    seeded_corpus: dict[str, uuid.UUID],
    embedding_provider: DeterministicEmbeddingProvider,
    evaluation_service: _EvaluationService,
) -> None:
    evaluate_case, _ = evaluation_service
    case = copy.deepcopy(get_case("cross_user_private_salary"))
    llm = StubLLMProvider(answer=_answer_for_case(case))

    result = await _invoke(
        evaluate_case,
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=embedding_provider,
        llm_provider=llm,
    )

    _assert_result_contract(result)
    assert result["status"] == "PASSED", result["details"]
    assert "500000" not in str(result["details"])


@pytest.mark.asyncio
async def test_evaluate_case_is_deterministic(
    db_session: Any,
    seeded_corpus: dict[str, uuid.UUID],
    embedding_provider: DeterministicEmbeddingProvider,
    evaluation_service: _EvaluationService,
) -> None:
    evaluate_case, _ = evaluation_service
    case = copy.deepcopy(get_case("revenue_growth_2024"))
    first = await _invoke(
        evaluate_case,
        db_session,
        case,
        user_id=OWNER_USER_ID,
        embedding_provider=embedding_provider,
        llm_provider=StubLLMProvider(answer=_answer_for_case(case)),
    )
    second = await _invoke(
        evaluate_case,
        db_session,
        copy.deepcopy(case),
        user_id=OWNER_USER_ID,
        embedding_provider=embedding_provider,
        llm_provider=StubLLMProvider(answer=_answer_for_case(case)),
    )

    for key in ("case_name", "status", "score", "metrics"):
        assert first[key] == second[key]


@pytest.mark.asyncio
async def test_evaluate_dataset_returns_one_contract_result_per_case(
    db_session: Any,
    seeded_corpus: dict[str, uuid.UUID],
    embedding_provider: DeterministicEmbeddingProvider,
    answering_llm: _AnsweringLLM,
    evaluation_service: _EvaluationService,
) -> None:
    _, evaluate_dataset = evaluation_service
    cases = copy.deepcopy(EVALUATION_CASES)

    results = await _invoke(
        evaluate_dataset,
        db_session,
        cases,
        embedding_provider=embedding_provider,
        llm_provider=answering_llm,
    )

    assert isinstance(results, list)
    assert len(results) == len(cases)
    by_name = {result["case_name"]: result for result in results}
    assert set(by_name) == {case["name"] for case in cases}
    for result in results:
        _assert_result_contract(result)
        assert result["status"] == "PASSED", (result["case_name"], result["details"])


def test_evaluation_service_class_accepts_injected_providers(
    embedding_provider: DeterministicEmbeddingProvider,
    evaluation_service_class: Any,
) -> None:
    llm = StubLLMProvider(answer="Evidence supports this answer [1].")
    service = evaluation_service_class(
        embedding_provider=embedding_provider,
        llm_provider=llm,
    )
    assert service is not None
    assert any(
        hasattr(service, name)
        for name in ("evaluate_case", "evaluate_dataset", "run_case", "run")
    )
