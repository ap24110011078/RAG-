from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram

from app.core import metrics


def _sample_value(registry: CollectorRegistry, name: str, labels: dict[str, str]) -> float:
    value = registry.get_sample_value(name, labels)
    return 0.0 if value is None else float(value)


def test_metric_helpers_record_expected_low_cardinality_labels() -> None:
    reg = CollectorRegistry()
    task_total = Counter('celery_tasks_submitted_total_t', 't', ['task_name'], registry=reg)
    task_done = Counter('celery_tasks_processed_total_t', 't', ['task_name','status'], registry=reg)
    task_dur = Histogram('celery_task_duration_seconds_t', 't', ['task_name'], registry=reg, buckets=(0.1,1.0))
    retrieval = Histogram('retrieval_latency_seconds_t', 't', ['operation'], registry=reg, buckets=(0.01,1.0))
    doc = Histogram('document_processing_duration_seconds_t', 't', ['status'], registry=reg, buckets=(0.1,1.0))
    doc_failures = Counter('document_processing_failures_total_t', 't', registry=reg)
    eval_total = Counter('evaluation_cases_total_t', 't', ['status'], registry=reg)
    eval_score = Histogram('evaluation_case_score_t', 't', registry=reg, buckets=(0.5,1.0))

    # Patch module collectors to isolated registry collectors.
    old = (metrics.CELERY_TASKS_SUBMITTED_TOTAL, metrics.CELERY_TASKS_PROCESSED_TOTAL, metrics.CELERY_TASK_DURATION_SECONDS,
           metrics.RETRIEVAL_LATENCY_SECONDS, metrics.DOCUMENT_PROCESSING_DURATION_SECONDS,
           metrics.DOCUMENT_PROCESSING_FAILURES_TOTAL, metrics.EVALUATION_CASES_TOTAL, metrics.EVALUATION_SCORE)
    try:
        metrics.CELERY_TASKS_SUBMITTED_TOTAL = task_total
        metrics.CELERY_TASKS_PROCESSED_TOTAL = task_done
        metrics.CELERY_TASK_DURATION_SECONDS = task_dur
        metrics.RETRIEVAL_LATENCY_SECONDS = retrieval
        metrics.DOCUMENT_PROCESSING_DURATION_SECONDS = doc
        metrics.DOCUMENT_PROCESSING_FAILURES_TOTAL = doc_failures
        metrics.EVALUATION_CASES_TOTAL = eval_total
        metrics.EVALUATION_SCORE = eval_score

        metrics.record_task_submitted('tasks.document_processing.process_document')
        metrics.record_task_completed('tasks.document_processing.process_document', 'SUCCESS', 0.01)
        metrics.observe_retrieval_latency('chat_retrieval', 0.02)
        metrics.observe_document_processing('failed', 0.5)
        metrics.record_evaluation_result('PASSED', 1.0)

        assert _sample_value(reg, 'celery_tasks_submitted_total_t_total', {'task_name': 'tasks.document_processing.process_document'}) == 1.0
        assert _sample_value(reg, 'celery_tasks_processed_total_t_total', {'task_name': 'tasks.document_processing.process_document', 'status': 'SUCCESS'}) == 1.0
        assert _sample_value(reg, 'retrieval_latency_seconds_t_count', {'operation': 'chat_retrieval'}) == 1.0
        assert _sample_value(reg, 'document_processing_duration_seconds_t_count', {'status': 'failed'}) == 1.0
        assert _sample_value(reg, 'document_processing_failures_total_t_total', {}) == 1.0
        assert _sample_value(reg, 'evaluation_cases_total_t_total', {'status': 'PASSED'}) == 1.0
        assert _sample_value(reg, 'evaluation_case_score_t_count', {}) == 1.0

        # Label sets are intentionally small/fixed.
        assert set(retrieval._labelnames) == {'operation'}
        assert set(doc._labelnames) == {'status'}
        assert set(eval_total._labelnames) == {'status'}
    finally:
        (metrics.CELERY_TASKS_SUBMITTED_TOTAL, metrics.CELERY_TASKS_PROCESSED_TOTAL, metrics.CELERY_TASK_DURATION_SECONDS,
         metrics.RETRIEVAL_LATENCY_SECONDS, metrics.DOCUMENT_PROCESSING_DURATION_SECONDS,
         metrics.DOCUMENT_PROCESSING_FAILURES_TOTAL, metrics.EVALUATION_CASES_TOTAL, metrics.EVALUATION_SCORE) = old


def test_metric_helpers_do_not_raise_on_collector_failure() -> None:
    class Boom:
        def labels(self, **kwargs):
            raise RuntimeError('boom')
        def inc(self):
            raise RuntimeError('boom')
        def observe(self, value):
            raise RuntimeError('boom')

    old = (metrics.RETRIEVAL_LATENCY_SECONDS, metrics.DOCUMENT_PROCESSING_DURATION_SECONDS, metrics.EVALUATION_CASES_TOTAL, metrics.EVALUATION_SCORE)
    try:
        metrics.RETRIEVAL_LATENCY_SECONDS = Boom()  # type: ignore[assignment]
        metrics.DOCUMENT_PROCESSING_DURATION_SECONDS = Boom()  # type: ignore[assignment]
        metrics.EVALUATION_CASES_TOTAL = Boom()  # type: ignore[assignment]
        metrics.EVALUATION_SCORE = Boom()  # type: ignore[assignment]

        # Should swallow metric backend failures.
        metrics.observe_retrieval_latency('chat_retrieval', 0.02)
        metrics.observe_document_processing('failed', 0.5)
        metrics.record_evaluation_result('ERROR', 0.0)
    finally:
        (metrics.RETRIEVAL_LATENCY_SECONDS, metrics.DOCUMENT_PROCESSING_DURATION_SECONDS, metrics.EVALUATION_CASES_TOTAL, metrics.EVALUATION_SCORE) = old
