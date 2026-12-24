"""Integration tests exercising the real application wiring.

These tests use the SQLite/FakeAsyncSession, LocalStorage and mocked Celery
doubles from ``tests/conftest.py``. They verify application-level flows, not
the external PostgreSQL/pgvector/Redis infrastructure itself.
"""
