"""Evaluation benchmark Celery task (T068).

Runs a dataset of deterministic evaluation cases through the real retrieval and
generation pipeline and returns a JSON-serialisable summary.  The Celery task is
a thin synchronous wrapper around :func:`run_evaluation_async`, which is the
injectable, directly testable core.

Production callers pass plain case mappings (see ``tests/fixtures``) and omit
the injection keywords.  Tests pass an in-memory SQLite session and stub
providers, so no Redis, worker process, embedding download or Gemini key is
needed.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from typing import Any

from app.core.logging import get_logger
from app.db.models import EvaluationCase
from app.db.session import async_session_factory
from app.rag.embedding_provider import EmbeddingProvider
from app.rag.llm_provider import LLMProvider
from app.services.evaluation_service import EvaluationService
from celery import Task
from celery_worker import celery_app
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

EVALUATION_TASK_NAME = "tasks.run_evaluation.run_evaluation"


@celery_app.task(  # type: ignore[untyped-decorator]
    name=EVALUATION_TASK_NAME,
    bind=True,
    max_retries=2,
    default_retry_delay=60,
)
def run_evaluation(
    self: Task,
    cases: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run an evaluation dataset in the background.

    Args:
        cases: Case mappings to evaluate. When omitted, persisted
            ``EvaluationCase`` rows are used.
        **kwargs: Test hooks (``db``, ``embedding_provider``, ``llm_provider``,
            ``user_id``). Production callers should omit them so Celery's JSON
            serializer stays happy.

    Returns:
        A JSON-serialisable summary with one structured result per case.
    """
    task_id = self.request.id if getattr(self, "request", None) else None
    return asyncio.run(
        run_evaluation_async(
            cases,
            task_id=task_id,
            db=kwargs.get("db"),
            embedding_provider=kwargs.get("embedding_provider"),
            llm_provider=kwargs.get("llm_provider"),
            user_id=kwargs.get("user_id"),
        )
    )


async def run_evaluation_async(
    cases: Sequence[dict[str, Any]] | None = None,
    *,
    task_id: str | None = None,
    db: AsyncSession | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Execute a benchmark run; injectable for hermetic tests."""

    async def _run(session: AsyncSession) -> dict[str, Any]:
        dataset = list(cases) if cases is not None else await _load_cases(session, user_id)
        service = EvaluationService(
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
        )
        results = await service.evaluate_dataset(session, dataset)
        passed = sum(1 for result in results if result["status"] == "PASSED")
        failed = sum(1 for result in results if result["status"] == "FAILED")
        errored = sum(1 for result in results if result["status"] == "ERROR")
        average = (
            sum(float(result["score"]) for result in results) / len(results)
            if results
            else 0.0
        )
        summary = {
            "task_id": task_id,
            "dataset_size": len(results),
            "passed": passed,
            "failed": failed,
            "errored": errored,
            "average_score": average,
            "results": results,
        }
        logger.info(
            "evaluation_run_completed",
            task_id=task_id,
            dataset_size=len(results),
            passed=passed,
            failed=failed,
            errored=errored,
        )
        return summary

    try:
        if db is not None:
            return await _run(db)
        async with async_session_factory() as session:
            return await _run(session)
    except Exception as exc:  # noqa: BLE001 - terminal, structured failure
        logger.error(
            "evaluation_run_failed",
            task_id=task_id,
            error_type=type(exc).__name__,
        )
        return _error_summary(task_id, exc)


async def _load_cases(
    db: AsyncSession,
    user_id: uuid.UUID | str | None,
) -> list[dict[str, Any]]:
    """Build case mappings from persisted ``EvaluationCase`` rows."""
    rows = (await db.execute(select(EvaluationCase))).scalars().all()
    requester = str(user_id) if user_id is not None else ""
    return [
        {
            "name": row.name,
            "query": row.query,
            "document_scope": list(row.document_scope or []),
            "expected_answer_contains": (
                [str(row.expected_answer)] if row.expected_answer else []
            ),
            "expected_source": None,
            "expect_no_evidence": False,
            "user_id": requester,
            "tags": list(row.tags or []),
        }
        for row in rows
    ]


def _error_summary(task_id: str | None, exc: Exception) -> dict[str, Any]:
    """Terminal, JSON-safe summary when the whole run fails."""
    return {
        "task_id": task_id,
        "dataset_size": 0,
        "passed": 0,
        "failed": 0,
        "errored": 1,
        "average_score": 0.0,
        "results": [
            {
                "case_name": "evaluation_run",
                "status": "ERROR",
                "score": 0.0,
                "metrics": {
                    "retrieval_relevance": 0.0,
                    "answer_grounding": 0.0,
                    "citation_correctness": 0.0,
                },
                "details": {
                    "error_type": type(exc).__name__,
                    "message": "Evaluation run could not be completed.",
                },
            }
        ],
        "error": "Evaluation run could not be completed.",
    }


__all__ = [
    "EVALUATION_TASK_NAME",
    "run_evaluation",
    "run_evaluation_async",
]
