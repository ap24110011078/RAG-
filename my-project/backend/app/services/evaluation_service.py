"""Deterministic quality evaluation for retrieval and grounded answers (T068).

An evaluation case is a plain mapping (see ``tests/fixtures/evaluation_cases.py``)
with semantic expectations — the phrases a correct answer must contain and the
document that should support it — and **no numeric ground-truth score**.  This
service runs each case through the same chat pipeline users exercise, then
derives three deterministic metrics from the observed evidence and answer:

* ``retrieval_relevance`` — the expected source appears in the cited evidence
  (or, for a no-evidence case, no evidence was cited at all);
* ``answer_grounding`` — every expected phrase is present in the answer (or the
  documented "not found" phrasing is used for a no-evidence case);
* ``citation_correctness`` — the citations are attributable to the expected
  source (or absent for a no-evidence case).

The overall score is the unweighted mean of those three metrics, so no
arbitrary model score is hard-coded.  Providers are injectable, which keeps the
service fully testable without a live LLM, embedding download, Redis or Celery.

When an ``EvaluationCase`` row with a matching name exists, the structured
result is denormalised into its ``last_*`` columns; plain-dict fixtures that
have no database row still return the same result shape.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.core.metrics import record_evaluation_result
from app.db.models import Document, EvaluationCase, EvaluationRun
from app.rag.embedding_provider import EmbeddingProvider
from app.rag.llm_provider import LLMProvider
from app.services.chat_service import ChatAnswer, ChatService

logger = get_logger(__name__)

NO_EVIDENCE_PHRASE = "could not find an answer"
METRIC_NAMES = ("retrieval_relevance", "answer_grounding", "citation_correctness")


class EvaluationService:
    """Run benchmark cases through the real chat pipeline deterministically."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        llm_provider: LLMProvider | None = None,
        top_k: int | None = None,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._llm_provider = llm_provider
        self._top_k = top_k

    async def evaluate_case(
        self,
        db: AsyncSession,
        case: Mapping[str, Any],
        *,
        user_id: uuid.UUID | str | None = None,
    ) -> dict[str, Any]:
        """Evaluate one case and return its structured, deterministic result."""
        case_name = str(case.get("name") or "unnamed_case")
        try:
            requester = user_id if user_id is not None else case.get("user_id")
            if requester is None:
                raise ValueError("An evaluation case needs a requesting user_id")
            resolved_user = (
                requester
                if isinstance(requester, uuid.UUID)
                else uuid.UUID(str(requester))
            )

            scope_ids = await self._resolve_scope(
                db, resolved_user, case.get("document_scope")
            )
            chat = ChatService(
                embedding_provider=self._embedding_provider,
                llm_provider=self._llm_provider,
                top_k=self._top_k,
            )
            answer = await chat.generate_answer(
                db,
                user_id=resolved_user,
                query=str(case.get("query") or ""),
                document_ids=scope_ids or None,
            )
            result = self._score(case, answer)
        except Exception as exc:  # noqa: BLE001 - case failures must not stop a run
            logger.warning(
                "evaluation_case_error",
                case_name=case_name,
                error_type=type(exc).__name__,
            )
            result = _error_result(case_name, exc)

        try:
            record_evaluation_result(str(result.get("status", "unknown")), result.get("score"))
        except Exception:
            pass
        persisted = await self._persist_result(db, case_name, result)
        if persisted is not None:
            result = {**result, **persisted}
        return result

    async def evaluate_dataset(
        self,
        db: AsyncSession,
        cases: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Evaluate every case in order, returning one result per case."""
        return [await self.evaluate_case(db, case) for case in cases]

    @staticmethod
    async def _resolve_scope(
        db: AsyncSession,
        user_id: uuid.UUID,
        scope: Sequence[Any] | None,
    ) -> list[uuid.UUID]:
        """Map a case scope to owned, non-deleted document IDs.

        Fixture cases use filenames; persisted ``EvaluationCase`` rows use
        document UUIDs. Both are accepted. IDs that are missing, soft-deleted
        or owned by somebody else are simply omitted: evaluation must never
        read another user's evidence.
        """
        if not scope:
            return []

        values = [str(value) for value in scope]
        ids: list[uuid.UUID] = []
        filenames: list[str] = []
        for value in values:
            try:
                ids.append(uuid.UUID(value))
            except ValueError:
                filenames.append(value)

        conditions = []
        if ids:
            conditions.append(Document.id.in_(ids))
        if filenames:
            conditions.append(Document.filename.in_(filenames))
        if not conditions:
            return []

        rows = (
            await db.execute(
                select(Document.id, Document.filename).where(
                    Document.owner_id == user_id,
                    Document.deleted_at.is_(None),
                    or_(*conditions),
                )
            )
        ).all()
        by_key: dict[str, uuid.UUID] = {}
        for row in rows:
            by_key[str(row.id)] = row.id
            by_key[str(row.filename)] = row.id
        return [by_key[value] for value in values if value in by_key]

    @staticmethod
    def _score(case: Mapping[str, Any], answer: ChatAnswer) -> dict[str, Any]:
        """Derive metrics from the answer/citations using the case expectations."""
        case_name = str(case.get("name") or "unnamed_case")
        expect_no_evidence = bool(case.get("expect_no_evidence", False))
        expected_source = case.get("expected_source")
        expected_phrases = [
            str(phrase)
            for phrase in (case.get("expected_answer_contains") or [])
            if str(phrase).strip()
        ]
        answer_text = str(answer.answer or "")
        lowered = answer_text.casefold()
        citation_filenames = [
            str(citation.filename)
            for citation in answer.citations
            if citation.filename
        ]
        matched = [p for p in expected_phrases if p.casefold() in lowered]
        missing = [p for p in expected_phrases if p not in matched]

        if expect_no_evidence:
            # A correct no-evidence case cites nothing and uses the documented
            # fallback phrasing instead of inventing an answer.
            retrieval_relevance = 1.0 if not answer.citations else 0.0
            answer_grounding = (
                1.0 if NO_EVIDENCE_PHRASE in lowered else 0.0
            )
            citation_correctness = 1.0 if not answer.citations else 0.0
        else:
            source_cited = (
                1.0 if expected_source in citation_filenames else 0.0
            )
            retrieval_relevance = source_cited
            answer_grounding = (
                len(matched) / len(expected_phrases) if expected_phrases else 0.0
            )
            citation_correctness = source_cited

        metrics = {
            "retrieval_relevance": retrieval_relevance,
            "answer_grounding": answer_grounding,
            "citation_correctness": citation_correctness,
        }
        score = sum(metrics.values()) / len(metrics)
        status = (
            "PASSED" if all(value >= 1.0 for value in metrics.values()) else "FAILED"
        )
        details: dict[str, Any] = {
            "answer": answer_text,
            "expected_source": expected_source,
            "citation_filenames": citation_filenames,
            "matched_phrases": matched,
            "missing_phrases": missing,
            "reason": answer.retrieval.get("reason"),
            "evidence_count": answer.retrieval.get("evidence_count", 0),
            "retrieval": dict(answer.retrieval),
        }
        return {
            "case_name": case_name,
            "status": status,
            "score": score,
            "metrics": metrics,
            "details": details,
        }

    @staticmethod
    async def _persist_result(
        db: AsyncSession,
        case_name: str,
        result: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """Persist a run row and denormalise the latest outcome into EvaluationCase.

        A durable ``EvaluationRun`` row is stored for every case outcome so
        quality can be audited over time (T070). If a matching ``EvaluationCase``
        exists, its ``last_*`` summary fields are updated too. Failures are
        swallowed so evaluation/reporting never breaks on persistence issues.
        """
        run_at = datetime.now(UTC)
        status = str(result["status"])
        score = float(result["score"])
        metrics = dict(result.get("metrics") or {})
        details = dict(result.get("details") or {})
        try:
            case_row = (
                await db.execute(
                    select(EvaluationCase).where(EvaluationCase.name == case_name)
                )
            ).scalars().first()

            run = EvaluationRun(
                evaluation_case_id=case_row.id if case_row is not None else None,
                case_name=case_name,
                status=status,
                score=score,
                metrics=metrics,
                details=details,
            )
            db.add(run)

            if case_row is not None:
                case_row.last_status = status
                case_row.last_score = score
                case_row.last_run_at = run_at
                case_row.last_run_details = {
                    "metrics": metrics,
                    "details": details,
                }

            await db.commit()
            await db.refresh(run)
            return {
                "run_id": str(run.id),
                "run_at": run.created_at.isoformat() if run.created_at else run_at.isoformat(),
                "evaluation_case_id": str(run.evaluation_case_id) if run.evaluation_case_id else None,
            }
        except Exception as exc:  # noqa: BLE001 - reporting never breaks evaluation
            logger.warning(
                "evaluation_result_persist_failed",
                case_name=case_name,
                error_type=type(exc).__name__,
            )
            await db.rollback()
            return None


def _error_result(case_name: str, exc: Exception) -> dict[str, Any]:
    """Build a structured ERROR result without leaking provider details."""
    return {
        "case_name": case_name,
        "status": "ERROR",
        "score": 0.0,
        "metrics": {name: 0.0 for name in METRIC_NAMES},
        "details": {
            "error_type": type(exc).__name__,
            "message": "Evaluation case could not be completed.",
        },
    }


async def evaluate_case(
    db: AsyncSession,
    case: Mapping[str, Any],
    *,
    user_id: uuid.UUID | str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
) -> dict[str, Any]:
    """Module-level convenience wrapper around :class:`EvaluationService`."""
    service = EvaluationService(
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
    )
    return await service.evaluate_case(db, case, user_id=user_id)


async def evaluate_dataset(
    db: AsyncSession,
    cases: Sequence[Mapping[str, Any]],
    *,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
) -> list[dict[str, Any]]:
    """Module-level convenience wrapper for running a whole dataset."""
    service = EvaluationService(
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
    )
    return await service.evaluate_dataset(db, cases)


__all__ = [
    "METRIC_NAMES",
    "NO_EVIDENCE_PHRASE",
    "EvaluationService",
    "evaluate_case",
    "evaluate_dataset",
]
