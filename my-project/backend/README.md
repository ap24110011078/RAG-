# Backend API — RAG Document Intelligence

FastAPI service for the Enterprise Document Intelligence Chatbot. It authenticates users,
accepts PDF uploads for asynchronous ingestion, and answers grounded questions with citations
restricted to the caller's own active documents.

## 1. Overview and Architecture

```text
my-project/
├── backend/    FastAPI app, SQLAlchemy models/migrations, RAG services, pytest suite
├── worker/     Celery tasks (document ingestion and evaluation benchmark)
├── frontend/   React + TypeScript + Vite SPA
└── infra/      Docker Compose files, Dockerfiles, .env.example
```

Request path for a question:

`FastAPI route (app/api/*)` → `auth/ownership dependency (app/api/dependencies.py)` →
`service (app/services/*)` → `retriever + hybrid ranker + citation/prompt builder (app/rag/*)` →
`configured embedding & LLM providers`.

Upload path:

`POST /api/documents/upload` → `document_service` (validate, SHA-256 dedupe, store PDF, commit) →
`Celery task tasks.document_processing.process_document` → parse/OCR, chunk, embed, persist
`DocumentPage`/`DocumentSection`/`DocumentChunk`, mark `APPROVED` or `FAILED`.

All routes are mounted under `/api` (configurable with `API_PREFIX` via `settings.api_prefix`, default `/api`).

## 2. Prerequisites and Installation

- Python 3.11+
- PostgreSQL 16 with the `pgvector` extension (production/real runs)
- Redis 7 (Celery broker/result backend and readiness check)
- Tesseract OCR binary (optional; OCR fallback during PDF parsing)
- Docker + Docker Compose (optional, for the full stack)

```bash
cd my-project/backend
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## 3. Environment Variable Setup

Settings are loaded by `app/core/config.py` from environment variables and an optional `.env`
file in the working directory. A documented template with placeholders is in
[`infra/.env.example`](../infra/.env.example). Copy it and fill in real values locally:

```bash
cp ../infra/.env.example .env
```

Key variables (all placeholders; never commit real secrets):

| Variable | Purpose | Default |
| --- | --- | --- |
| `DATABASE_URL` | Async PostgreSQL URL (`postgresql+asyncpg://...`) | `postgresql+asyncpg://rag:rag@localhost:5432/rag_db` |
| `REDIS_URL` | Redis URL used by the readiness probe | `redis://localhost:6379/0` |
| `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` | Celery broker/results | `redis://localhost:6379/0`, `redis://localhost:6379/1` |
| `JWT_SECRET_KEY` | HS256 signing key; **must be changed in production** | `change-me-in-production` |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | Access-token lifetime | `30` |
| `STORAGE_PATH` | Shared directory for original PDFs | `./storage` |
| `GEMINI_API_KEY` | Required for real Gemini answers | empty |
| `GEMINI_MODEL`, `GEMINI_API_BASE_URL` | LLM model and endpoint | `gemini-2.0-flash`, Google v1beta URL |
| `EMBEDDING_MODEL` | Sentence-transformer embedding model | `BAAI/bge-small-en-v1.5` |
| `CHAT_TOP_K`, `CHAT_MAX_CITATIONS`, `CHAT_MAX_EVIDENCE_CHARS` | Retrieval/evidence limits | `5`, `8`, `12000` |
| `CONVERSATION_HISTORY_LIMIT` | Default history messages | `20` |
| `CORS_ORIGINS` | Comma-separated allowed browser origins | `http://localhost:5173,http://localhost:3000` |
| `LOG_LEVEL`, `LOG_FORMAT`, `ENVIRONMENT`, `DEBUG` | Logging/runtime mode | `INFO`, `json`, `development`, `False` |

The default `JWT_SECRET_KEY` is a development placeholder and must be replaced with a long random
secret before deploying. Frontend uses `VITE_API_BASE_URL` (see `frontend/README.md`).

## 4. Backend and Frontend Startup

Backend (local):

```bash
cd my-project/backend
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

Celery worker (separate terminal; requires Redis, PostgreSQL, and shared `STORAGE_PATH`):

```bash
cd my-project/worker
celery -A celery_worker worker --loglevel=info
```

Frontend:

```bash
cd my-project/frontend
npm install
npm run dev           # http://localhost:5173
```

Full stack via Docker Compose (see `infra/README.md` for override/prod files):

```bash
cd my-project/infra
cp .env.example .env  # fill in placeholders
docker compose up --build
```

## 5. Database Migrations

Alembic config lives in `backend/alembic.ini` (`script_location = app/db/migrations`) and reads
`DATABASE_URL` from the environment:

```bash
cd my-project/backend
alembic upgrade head
alembic current
```

Revisions: `0001_initial_schema.py`, `0002_evaluation_runs.py`,
`0003_document_failure_metadata.py`. `infra/postgres-init.sql` enables the `pgvector` extension
for fresh Compose databases.

## 6. Registration, Login and Authentication

Only `/api/health/live`, `/api/health/ready`, `/api/auth/register` and `/api/auth/login` are
public; all other endpoints require `Authorization: Bearer <access_token>`. Passwords are
hashed with Argon2; the hash is never returned. Registration requires an 8–128 character
password; login accepts 1–128 characters.

**Register** — `POST /api/auth/register` (201; 409 on duplicate email; 422 on invalid email/password)

```json
{"email": "user@example.com", "password": "<your-password>"}
```

```json
{"id": "11111111-1111-1111-1111-111111111111", "email": "user@example.com",
 "is_active": true, "created_at": "2026-01-01T00:00:00Z"}
```

**Login** — `POST /api/auth/login` (200; 401 "Invalid email or password" for bad credentials;
403 for inactive accounts)

```json
{"email": "user@example.com", "password": "<your-password>"}
```

```json
{"access_token": "<jwt-access-token>", "token_type": "bearer"}
```

**Current user** — `GET /api/auth/me` (200; 401 without a valid token; 403 if inactive) returns
the same `UserResponse` shape as register. Invalid, expired or deleted-user tokens yield 401.

## 7. Document Upload and Processing Lifecycle

**Upload** — `POST /api/documents/upload` (`multipart/form-data`, field `file`, PDF only, max 25 MB)

```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -H "Authorization: Bearer <access_token>" \
  -F "file=@report.pdf;type=application/pdf"
```

Response (201; 200 with `is_duplicate: true` when the same user re-uploads identical content,
and `task_id: null`):

```json
{"id": "22222222-2222-2222-2222-222222222222", "filename": "report.pdf",
 "content_hash": "<sha256-hex>", "status": "UPLOADED", "mime_type": "application/pdf",
 "file_size_bytes": 12345, "uploaded_at": "2026-01-01T00:00:00Z",
 "processed_at": null, "error_message": null, "is_duplicate": false,
 "task_id": "00000000-0000-0000-0000-000000000001"}
```

Lifecycle: `UPLOADED` → `PROCESSING` → `APPROVED` (searchable) or `FAILED` (with a sanitized
`error_message`; structured failure metadata is persisted internally but not exposed by the
API). Only `APPROVED`, non-deleted documents contribute to retrieval. Invalid filenames, path
separators, MIME types, empty files and oversized uploads are rejected with 400
(`error_code: "INVALID_FILE"`).

## 8. Document Listing, Status, Deletion and Retry

All document routes require authentication and check ownership (`403` for another user's
document, `404` for missing or soft-deleted documents, `422` for malformed UUIDs).

- `GET /api/documents?page=1&page_size=20` — owned active documents, newest first.
  `page >= 1`, `1 <= page_size <= 100`.
  Response: `{"items": [DocumentResponse, ...], "total": 1, "page": 1, "page_size": 20}`.
- `GET /api/documents/{document_id}` — single `DocumentResponse`.
- `GET /api/documents/{document_id}/status` —
  `{"id": "...", "status": "APPROVED", "error_message": null, "processed_at": "..."}`.
- `DELETE /api/documents/{document_id}` — `204` soft delete (`deleted_at` set; row retained for
  citation history), excluded from listings and retrieval. Deleting twice returns `404`.
- `POST /api/documents/{document_id}/retry` — `202` requeues a `FAILED` document and returns
  `DocumentResponse` plus `task_id`; non-failed documents yield `409`.

## 9. Conversation and Chat APIs

Both chat entry points enforce ownership/deletion in retrieval; asking about foreign or deleted
documents returns the documented no-evidence answer rather than leaking content.

**Standalone query** — `POST /api/chat/query`

```json
{"query": "What was revenue growth in 2024?", "document_ids": ["22222222-2222-2222-2222-222222222222"]}
```

`query` is 1–2000 non-whitespace characters; `document_ids` is optional, max 100 UUIDs.

**Conversations**

- `POST /api/conversations` — body `{"title": "...", "document_scope": ["<uuid>"]}` (both
  optional; `title` max 512 chars, `document_scope` max 100 UUIDs; scope IDs must be owned and
  active or the request fails with `400`). Returns
  `{"id": "...", "title": "...", "document_scope": [...], "created_at": "...", "updated_at": "..."}`.
- `GET /api/conversations?page=1&page_size=20` — owner-scoped paginated list
  (`{"items": [...], "total": ..., "page": ..., "page_size": ...}`).
- `PATCH /api/conversations/{conversation_id}` — body `{"document_scope": ["<uuid>"]}` or
  `{"document_scope": null}` to search all active owned documents.
- `GET /api/conversations/{conversation_id}/messages?limit=20` — chronological history
  (`1 <= limit <= 200`), returning `{"items": [MessageResponse, ...], "total": N}`.
- `POST /api/conversations/{conversation_id}/messages` — body
  `{"content": "How did it change?", "document_ids": ["<uuid>"]}` (`content` 1–2000 chars;
  `document_ids` optional, max 100). Rewrites follow-ups against history, generates an answer,
  and persists the user and assistant turns. Returns `201` with `conversation_id`, `answer`,
  `content`, `standalone_query`, `citations`, `retrieval`, `user_message`, `assistant_message`.

Provider failures in chat or message endpoints return `503` with
`{"detail": "Answer generation is temporarily unavailable. Please try again later."}` and no
configuration/credential details.

## 10. Document Scope Behavior

- `document_ids` on `POST /api/chat/query` and `POST /api/conversations/{id}/messages` narrows
  retrieval to those UUIDs for that request. Empty/omitted means all active owned documents,
  except in conversation messages where an empty `document_ids` falls back to the conversation's
  persisted `document_scope`.
- `document_scope` on conversation create/patch is validated at write time against active,
  owned documents (foreign, deleted and unknown IDs return a generic `400`).
- The retriever always joins against `Document.owner_id` and excludes `deleted_at IS NOT NULL`,
  so even unknown or foreign IDs supplied directly to query/message endpoints can never expose
  another user's content.

## 11. Citation and Retrieval Response Structure

`POST /api/chat/query` returns `ChatQueryResponse`:

```json
{
  "query": "What was revenue growth in 2024?",
  "standalone_query": "What was revenue growth in 2024?",
  "answer": "Revenue grew 15 percent to 12 million [1].",
  "citations": [
    {"index": 1, "chunk_id": "...", "document_id": "...", "filename": "annual_report.pdf",
     "page_number": 4, "section_id": null, "heading": "Financial results",
     "snippet": "Revenue grew 15 percent ...", "score": 0.91,
     "sources": ["semantic", "keyword"], "metadata": {}}
  ],
  "retrieval": {
    "top_k": 5, "document_ids": ["..."], "semantic_results": 3, "keyword_results": 3,
    "fused_results": 4, "evidence_count": 1, "evidence_truncated": false,
    "retrieval_latency_ms": 12.3, "total_latency_ms": 45.6,
    "sources": {"semantic": 2, "keyword": 1, "both": 1},
    "provider": "gemini", "model": "gemini-2.0-flash", "finish_reason": "STOP",
    "usage": {}, "reason": null
  }
}
```

When retrieval finds no evidence, `answer` is exactly
`"I could not find an answer in the provided documents."`, `citations` is `[]`, and
`retrieval.reason` is `"no_evidence"`; no LLM call is made. `retrieval.reason` can also be
`"insufficient_evidence"` when the LLM returns that fallback answer.

## 12. Evaluation Service and Task

There is **no HTTP evaluation endpoint**. Evaluation is run in the worker via the Celery task
`tasks.run_evaluation.run_evaluation` (`worker/tasks/run_evaluation.py`) or directly through
`app.services.evaluation_service.EvaluationService` / `evaluate_case` /
`evaluate_dataset`. The task accepts an optional list of case mappings (defaults to persisted
`EvaluationCase` rows) and returns a JSON-serialisable summary:

```json
{"task_id": "<celery-task-id>", "dataset_size": 2, "passed": 2, "failed": 0,
 "errored": 0, "average_score": 1.0, "results": [...]}
```

Each case result has `case_name`, `status` (`PASSED`/`FAILED`/`ERROR`), `score`,
`metrics` (`retrieval_relevance`, `answer_grounding`, `citation_correctness` in `[0, 1]`), and
`details`. Outcomes are persisted as `EvaluationRun` rows and mirrored onto
`EvaluationCase.last_*` columns when a matching case exists. Case errors never expose provider
secrets and never abort the dataset. Prometheus counters/histograms are recorded with fixed,
low-cardinality labels (no user IDs, case names or filenames).

## 13. Health and Readiness Endpoints

- `GET /api/health/live` → `200 {"status": "alive"}` (process liveness; no dependency checks).
- `GET /api/health/ready` → `200` with `{"status": "ready", "app": ..., "version": ...,
  "environment": ..., "timestamp": ..., "checks": {"database": {"status": "ok"},
  "redis": {"status": "ok"}}}`; `503` with `"status": "not_ready"` when either dependency
  fails. Error details are logged, never returned.

## 14. Test Commands

Backend tests are hermetic: pytest replaces PostgreSQL/pgvector with SQLite,
storage with a temporary `LocalStorage`, Celery publishing with a mock, and providers with
deterministic fakes.

```bash
cd my-project/backend
pytest
ruff check app tests ../worker
mypy app ../worker
```

Frontend:

```bash
cd my-project/frontend
npm run test
npx tsc --noEmit
npm run build
```

## 15. Known Infrastructure Limitations

- The pytest suite does **not** run real PostgreSQL/pgvector, Redis, Celery workers, Gemini,
  BAAI embedding downloads or Tesseract; SQL/routing, ingestion core and upload-to-answer flow
  are exercised with local doubles instead.
- Docker Compose healthchecks and startup have been validated statically (YAML parse); a Docker
  daemon was not available in this environment.
- `GEMINI_API_KEY` must be supplied for live answers; without it the app can run health, auth,
  upload and persistence flows, but chat generation returns `503` when the provider is unavailable.
- `POST /api/documents/upload` caps uploads at 25 MB (`validate_file_upload` defaults to 50 MB
  for direct helper use). OCR quality depends on the host Tesseract installation.
- `/api/health/ready` requires both PostgreSQL and Redis; PostgreSQL readiness uses a `SELECT 1`
  query rather than verifying that migrations have been applied.

## 16. Observability and Runtime Operations (T080)

### Logging (implementation: `app/core/logging.py`, `app/core/config.py`, `app.py`)

- **Configuration:** `configure_logging()` runs during FastAPI lifespan startup (`app.py`). Worker startup calls it in `worker/celery_worker.py`. `get_logger(name)` returns a `structlog` bound logger.
- **Format/levels:** `LOG_LEVEL` (default `INFO`, uppercased; invalid values fall back to `INFO`) and `LOG_FORMAT` (`json` default -> `JSONRenderer`, otherwise `ConsoleRenderer`). Processors add contextvars, log level, logger name, ISO timestamp, stack info, and formatted exceptions. Root/uvicorn handlers are cleared and replaced with a single stdout handler.
- **Request/task logging:** `app/core/metrics.py` logs `http_request_timing` (method/path/status/duration_ms) and task metrics (`task_submitted_metric`, `task_completed_metric` with task name/status/duration). `time_task()` marks context `FAILURE` on exception. Document/chat/evaluation services and the worker emit structured events (e.g. `document_uploaded`, `document_processing_task_started/completed/failed`, `chat_*`, `evaluation_run_*`).
- **Errors/exceptions:** FastAPI handlers in `app/core/exceptions.py` log warnings for 4xx/domain errors and `unhandled_exception` with `exc_info=True` for unexpected failures; responses remain sanitized. Worker failure path logs `document_processing_failed` (type only) and `document_processing_failure_persist_failed` with `logger.exception`.
- **Never log:** passwords, JWTs/`Authorization` headers, `GEMINI_API_KEY`/`JWT_SECRET_KEY`, raw document bytes, full storage paths in API responses, stack traces in API payloads, or provider credential details. Health checks log only `error_type`.
- **Inspect logs:** local backend: run uvicorn in a terminal and read stdout. Worker: run Celery worker in its own terminal. Docker (static config): `docker compose logs -f backend` / `docker compose logs -f worker` from `my-project/infra` (requires Docker; not runtime-validated here).

### Health and readiness (`app/api/health.py`, mounted under `settings.api_prefix`, default `/api`)

| Endpoint | Purpose | Healthy | Unhealthy |
| --- | --- | --- | --- |
| `GET /api/health/live` | Liveness: process is running (no dependency checks) | `200 {"status":"alive"}` | process down / no response |
| `GET /api/health/ready` | Readiness: DB + Redis reachable | `200` with `status:"ready"`, `app/version/environment/timestamp`, `checks.database.status:"ok"`, `checks.redis.status:"ok"` | `503` with `status:"not_ready"` and per-check `status:"error"` (no exception details leaked) |

- **DB check:** `SELECT 1` via `app.db.session.engine.connect()`. **Redis check:** `Redis.from_url(settings.redis_url, socket_connect_timeout=1, socket_timeout=1)` + `ping()` with 1.5s timeout; client closed in `finally`.
- **Troubleshooting:** DB `error` -> verify `DATABASE_URL`, Postgres reachability/credentials, pgvector init, migrations (`alembic current/upgrade head`); readiness does not prove migrations are applied. Redis `error` -> verify `REDIS_URL`, Redis process/port/auth/TLS, and that broker/result backend hosts resolve (`CELERY_BROKER_URL`/`CELERY_RESULT_BACKEND`).
- **Deployment use:** use `/api/health/live` for process restart probes and `/api/health/ready` for traffic gating/load-balancer readiness; do not route traffic when ready returns 503.

### Document processing failures and retry

- **Lifecycle:** upload stores PDF and creates row as `UPLOADED`; worker (`tasks.document_processing.process_document`, `bind=True`, `max_retries=3`, `default_retry_delay=60`) marks `PROCESSING`, parses/OCRs/chunks/embeds/persists, then marks `APPROVED` or `FAILED`. Invalid IDs return `FAILED` result; missing rows return `NOT_FOUND`; already-approved rows are skipped.
- **Failure recording:** `document_service.mark_failed` / `set_status` stores safe `error_message` (trimmed, max 500 chars), `failed_at`, and structured `failure_metadata` (`message`, `stage`, `task_id`, `error_type`, `occurred_at`, bounded `history`, retry markers). Worker also persists safe failure metadata and never leaves a document stuck in `PROCESSING` on handled exceptions (rollback then terminal `FAILED` update).
- **Retry:** `POST /api/documents/{document_id}/retry` (owner-only) accepts only non-deleted `FAILED` documents (`400` otherwise, `404` missing/deleted, `403` foreign). Service marks `PROCESSING` (clears active error, preserves failure history with `last_retry_requested_at`/`status:"retrying"`), enqueues `DOCUMENT_PROCESSING_TASK`; if enqueue fails it records a safe failure and returns 503. Duplicate upload content is not re-enqueued.
- **Diagnose common ingestion failures:** check `GET /api/documents/{id}/status` (`error_message` is safe/user-facing), backend/worker logs for `document_processing_*` events, confirm storage file exists under `STORAGE_PATH`, confirm Celery worker is running and Redis reachable, confirm embedding model availability and Tesseract for scanned PDFs. If retry fails, the document returns to `FAILED` with an updated safe message/history; inspect logs by `document_id`/`task_id`.

### Metrics and evaluation telemetry (`app/core/metrics.py`)

Metrics are Prometheus collectors (no `/metrics` HTTP endpoint is exposed by default). Names/labels:

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `http_request_duration_seconds` | Histogram | `method`, `path`, `status_code` | HTTP latency |
| `http_requests_total` | Counter | `method`, `path`, `status_code` | HTTP request count |
| `http_requests_in_flight` | Gauge | `method` | In-flight requests |
| `celery_tasks_submitted_total` | Counter | `task_name` | Tasks dispatched |
| `celery_tasks_processed_total` | Counter | `task_name`, `status` | Task completions |
| `celery_task_duration_seconds` | Histogram | `task_name` | Task duration |
| `retrieval_latency_seconds` | Histogram | `operation` | Retrieval latency (e.g. chat retrieval) |
| `document_processing_duration_seconds` | Histogram | `status` | Processing duration by terminal status |
| `document_processing_failures_total` | Counter | *(none)* | Failed processing runs (incremented when status is `failed`) |
| `evaluation_cases_total` | Counter | `status` | Evaluation outcomes |
| `evaluation_case_score` | Histogram | *(none)* | Evaluation score distribution |

Evaluation outcomes are `PASSED`/`FAILED`/`ERROR` (see `app/services/evaluation_service.py`, `worker/tasks/run_evaluation.py`); persisted as `EvaluationRun` rows and mirrored to `EvaluationCase.last_*` when present. Metric recording is best-effort and never breaks requests/tasks.

### Runtime/startup troubleshooting

- **Start:** backend `uvicorn app:app --reload --host 0.0.0.0 --port 8000` (from `backend/`); worker `celery -A celery_worker worker --loglevel=info` (from `worker/`); frontend `npm run dev` (from `frontend/`).
- **Stop:** Ctrl+C in each process; for Docker use `docker compose down` (not runtime-validated).
- **Common startup issues:** missing env vars / wrong `DATABASE_URL` or `REDIS_URL` -> readiness 503 and startup/log errors; missing `GEMINI_API_KEY` -> chat generation returns 503; missing Tesseract -> OCR/scanned PDF failures; missing migrations -> DB errors (run `alembic upgrade head`); port conflicts on 8000/5173/5432/6379.
- **Secrets/production:** set a strong `JWT_SECRET_KEY`, real DB/Redis credentials, and provider keys via environment/secret manager; keep `DEBUG=false`, restrict `CORS_ORIGINS`, and never commit `.env`.
- **Readiness checklist:** env vars set, migrations applied, Postgres+Redis reachable, backend `/api/health/live` and `/api/health/ready` return 200, worker connected to same broker/backend/storage, frontend `VITE_API_BASE_URL` points to API.