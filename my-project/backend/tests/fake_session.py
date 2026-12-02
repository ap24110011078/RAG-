"""Async facade over a real synchronous SQLAlchemy ``Session``.

Production code awaits ``AsyncSession`` methods backed by PostgreSQL + asyncpg. Tests need the
same interface without a database server, so this class exposes the subset of the async session
API used by the services on top of an ordinary SQLite-backed ``Session``. SQL is genuinely
executed: constraints, transactions, ordering and aggregates behave as in production for the
statements the services issue.

Tests should not build this directly; use the ``db_session`` fixture in ``tests/conftest.py``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy.orm import Session


class FakeAsyncSession:
    """Drop-in stand-in for ``AsyncSession`` that runs every statement synchronously."""

    def __init__(self, session: Session) -> None:
        self._session = session

    @property
    def sync_session(self) -> Session:
        """The underlying ``Session`` (mirrors ``AsyncSession.sync_session``)."""
        return self._session

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.execute(statement, *args, **kwargs)

    async def scalar(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalar(statement, *args, **kwargs)

    async def scalars(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalars(statement, *args, **kwargs)

    async def get(self, entity: Any, ident: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.get(entity, ident, *args, **kwargs)

    def add(self, instance: Any) -> None:
        self._session.add(instance)

    async def delete(self, instance: Any) -> None:
        self._session.delete(instance)

    async def flush(self, objects: Iterable[Any] | None = None) -> None:
        self._session.flush(objects)

    async def commit(self) -> None:
        self._session.commit()

    async def rollback(self) -> None:
        self._session.rollback()

    async def refresh(self, instance: Any, attribute_names: Iterable[str] | None = None) -> None:
        self._session.refresh(instance, attribute_names)

    async def close(self) -> None:
        self._session.close()

    async def __aenter__(self) -> FakeAsyncSession:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()
