"""Health check endpoints (liveness/readiness) with safe dependency checks."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from sqlalchemy import text

from app.core.config import settings
from app.core.logging import get_logger
from app.db.session import engine

logger = get_logger(__name__)

router = APIRouter(prefix="/health", tags=["health"])


def _base_payload() -> dict[str, Any]:
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "timestamp": datetime.now(UTC).isoformat(),
    }


async def _check_database() -> dict[str, Any]:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as exc:  # noqa: BLE001 - health must never leak details
        logger.warning("health_database_check_failed", error_type=type(exc).__name__)
        return {"status": "error"}


async def _check_redis() -> dict[str, Any]:
    client: Redis | None = None
    try:
        client = Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=1,
            socket_timeout=1,
            decode_responses=False,
        )
        await asyncio.wait_for(client.ping(), timeout=1.5)
        return {"status": "ok"}
    except Exception as exc:  # noqa: BLE001 - health must never leak details
        logger.warning("health_redis_check_failed", error_type=type(exc).__name__)
        return {"status": "error"}
    finally:
        if client is not None:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                pass


@router.get("/live")
async def liveness() -> dict[str, str]:
    """Liveness probe - confirms the process is running."""
    return {"status": "alive"}


@router.get("/ready")
async def readiness() -> JSONResponse:
    """Readiness probe - confirms critical dependencies are reachable."""
    db_check, redis_check = await asyncio.gather(_check_database(), _check_redis())
    checks = {"database": db_check, "redis": redis_check}
    ready = all(item.get("status") == "ok" for item in checks.values())
    payload = {
        **_base_payload(),
        "status": "ready" if ready else "not_ready",
        "checks": checks,
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )
