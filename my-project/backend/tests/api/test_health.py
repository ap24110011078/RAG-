"""Health endpoint API tests (T071)."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_liveness(client: AsyncClient) -> None:
    response = await client.get("/api/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


@pytest.mark.asyncio
async def test_readiness_reports_healthy_dependencies(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def ok_db():
        return {"status": "ok"}

    async def ok_redis():
        return {"status": "ok"}

    monkeypatch.setattr("app.api.health._check_database", ok_db)
    monkeypatch.setattr("app.api.health._check_redis", ok_redis)

    response = await client.get("/api/health/ready")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["app"]
    assert data["version"]
    assert data["environment"]
    assert data["timestamp"]
    assert data["checks"] == {"database": {"status": "ok"}, "redis": {"status": "ok"}}
    assert "postgres" not in str(data).lower()
    assert "redis://" not in str(data).lower()


@pytest.mark.asyncio
async def test_readiness_reports_unhealthy_dependency_without_details(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def ok_db():
        return {"status": "ok"}

    async def bad_redis():
        return {"status": "error"}

    monkeypatch.setattr("app.api.health._check_database", ok_db)
    monkeypatch.setattr("app.api.health._check_redis", bad_redis)

    response = await client.get("/api/health/ready")

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "not_ready"
    assert data["checks"]["database"] == {"status": "ok"}
    assert data["checks"]["redis"] == {"status": "error"}
    assert "traceback" not in str(data).lower()
    assert "exception" not in str(data).lower()
    assert "password" not in str(data).lower()
