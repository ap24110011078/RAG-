"""Shared pytest fixtures for the backend test suite.

External infrastructure is replaced with in-process doubles so the suite runs without Docker,
PostgreSQL, or Redis:

- **Database** — every test gets a throwaway SQLite database file. The models use two
  PostgreSQL-only column types (``UUID`` and the pgvector ``Vector``); only their DDL rendering
  is adapted below, values keep their production bind/result processing. Sessions are wrapped in
  :class:`~tests.fake_session.FakeAsyncSession` and injected in place of ``get_db_session``, so
  services execute real SQL (unique constraints, transactions, ordering) through the very
  dependency the API uses.
- **Storage** — a ``LocalStorage`` rooted in the test's temporary directory replaces
  ``get_storage``.
- **Celery** — ``celery_client.send_task`` is replaced by a mock so nothing is published.

The database/storage overrides are autouse so that tests written against the application object
(e.g. the T019 upload contract tests) never touch developer-local state.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import URL, create_engine
from sqlalchemy.dialects.postgresql import UUID as PostgresUUID
from sqlalchemy.engine import Engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import ARRAY

from app import app
from app.api.chat import get_chat_embedding_provider, get_chat_llm_provider
from app.core.security import create_access_token
from app.db.base import Base
from app.db.models import User
from app.db.session import get_db_session
from app.storage import LocalStorage, get_storage
from app.tasks.celery_app import celery_client
from tests.fake_providers import DeterministicEmbeddingProvider, StubLLMProvider
from tests.fake_session import FakeAsyncSession

MOCK_TASK_ID = "00000000-0000-0000-0000-000000000001"


# ---------------------------------------------------------------------------
# PostgreSQL-only column types, rendered portably for the SQLite test database
# ---------------------------------------------------------------------------


@compiles(PostgresUUID, "sqlite")
def _render_uuid_as_text(type_: Any, compiler: Any, **kw: Any) -> str:
    """UUID primary/foreign keys are stored as 32-character strings."""
    return "CHAR(32)"


@compiles(ARRAY, "sqlite")
def _render_array_as_text(type_: Any, compiler: Any, **kw: Any) -> str:
    """pgvector's ``Vector`` is a decorator over ``ARRAY(Float)``; only NULLs are stored here."""
    return "TEXT"


def create_test_engine(database_file: Path) -> Engine:
    """Create an engine for a throwaway SQLite database at ``database_file``."""
    return create_engine(
        URL.create("sqlite", database=str(database_file)),
        connect_args={"check_same_thread": False},
    )


@dataclass
class TestInfrastructure:
    """Handles for the doubles installed for the current test."""

    engine: Engine
    session_factory: sessionmaker[Session]
    storage: LocalStorage
    send_task: MagicMock


@pytest.fixture(autouse=True)
def infra(tmp_path: Path) -> Iterator[TestInfrastructure]:
    """Isolate the application from PostgreSQL, the real storage root, and Celery."""
    engine = create_test_engine(tmp_path / "test.db")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    storage = LocalStorage(root_path=tmp_path / "storage")

    mock_result = MagicMock()
    mock_result.id = MOCK_TASK_ID

    async def override_get_db_session() -> AsyncIterator[FakeAsyncSession]:
        session = FakeAsyncSession(session_factory())
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    app.dependency_overrides[get_db_session] = override_get_db_session
    app.dependency_overrides[get_storage] = lambda: storage
    # Chat tests exercise the real pipeline and routes, but never download
    # embedding weights or call Gemini.  Individual tests can override these
    # again with a more specific fake.
    app.dependency_overrides[get_chat_embedding_provider] = (
        lambda: DeterministicEmbeddingProvider()
    )
    app.dependency_overrides[get_chat_llm_provider] = lambda: StubLLMProvider()

    try:
        with patch.object(celery_client, "send_task", return_value=mock_result) as send_task:
            yield TestInfrastructure(engine, session_factory, storage, send_task)
    finally:
        app.dependency_overrides.pop(get_db_session, None)
        app.dependency_overrides.pop(get_storage, None)
        app.dependency_overrides.pop(get_chat_embedding_provider, None)
        app.dependency_overrides.pop(get_chat_llm_provider, None)
        engine.dispose()


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def db_session(infra: TestInfrastructure) -> Iterator[FakeAsyncSession]:
    """Session for driving services directly in unit tests."""
    session = FakeAsyncSession(infra.session_factory())
    yield session
    session.sync_session.close()


@pytest.fixture
def make_user(infra: TestInfrastructure) -> Callable[..., Awaitable[User]]:
    """Factory that persists a user and returns it (detached, with all columns loaded)."""

    async def _make_user(email: str = "user@example.com", *, is_active: bool = True) -> User:
        async with FakeAsyncSession(infra.session_factory()) as session:
            user = User(email=email, password_hash="not-a-real-hash", is_active=is_active)
            session.add(user)
            await session.commit()
            await session.refresh(user)
            return user

    return _make_user


@pytest.fixture
def auth_headers() -> Callable[[User], dict[str, str]]:
    """Build a Bearer header carrying a real access token for ``user``."""

    def _auth_headers(user: User) -> dict[str, str]:
        return {"Authorization": f"Bearer {create_access_token(str(user.id))}"}

    return _auth_headers


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------


@pytest.fixture
async def client(infra: TestInfrastructure) -> AsyncIterator[AsyncClient]:
    """HTTP client bound to the application with the test doubles installed."""
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client
