# src/kirana/api/health.py
# pylint: disable=import-outside-toplevel  # kirana.tasks.app.celery_app — циклический импорт с tasks

import structlog
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from kirana.core.circuit_breaker import CircuitBreaker, CircuitState
from kirana.database.postgres.session import db_session_manager

logger = structlog.get_logger(__name__)

# Circuit breakers для каждого сервиса
postgres_circuit = CircuitBreaker(
    failure_threshold=3,
    recovery_timeout=30.0,
    name="postgres",
)
elasticsearch_circuit = CircuitBreaker(
    failure_threshold=3,
    recovery_timeout=30.0,
    name="elasticsearch",
)
qdrant_circuit = CircuitBreaker(
    failure_threshold=3,
    recovery_timeout=30.0,
    name="qdrant",
)
celery_circuit = CircuitBreaker(
    failure_threshold=2,
    recovery_timeout=60.0,
    name="celery",
)

router = APIRouter(prefix="/api/v1/health", tags=["health"])


@router.get("/")
async def health_check() -> dict[str, str]:
    """Базовый health check - проверяет доступность API."""
    return {"status": "ok"}


async def _check_postgres_ready(checks: dict[str, bool]) -> None:
    """Проверка PostgreSQL, результат пишется в checks['postgres']."""
    try:
        if postgres_circuit.get_state() == CircuitState.OPEN:
            checks["postgres"] = False
            logger.warning("PostgreSQL circuit breaker is OPEN")
        else:

            async def _ping() -> None:
                async with db_session_manager.get_session() as session:
                    await session.execute(text("SELECT 1"))

            await postgres_circuit.call_async(_ping)
            checks["postgres"] = True
    except (OSError, ConnectionError, TimeoutError, ValueError, TypeError):
        logger.exception("PostgreSQL check failed")
        checks["postgres"] = False


async def _check_elasticsearch_ready(request: Request, checks: dict[str, bool]) -> None:
    """Проверка Elasticsearch, результат в checks['elasticsearch']."""
    es_client = getattr(request.app.state, "es_client", None)
    if not es_client:
        logger.error("Elasticsearch client is not initialized in app.state")
        checks["elasticsearch"] = False
        return
    try:
        if elasticsearch_circuit.get_state() == CircuitState.OPEN:
            checks["elasticsearch"] = False
            logger.warning("Elasticsearch circuit breaker is OPEN")
        else:

            async def _ping_es() -> bool:
                if not await es_client.ping():
                    return False
                try:
                    raw_es = getattr(es_client, "client", es_client)
                    index_settings = await raw_es.indices.get_settings(
                        index="chunks",
                        name="index.blocks.read_only_allow_delete",
                    )
                    for settings in index_settings.values():
                        blocks = settings.get("settings", {}).get("index", {}).get("blocks", {})
                        if blocks.get("read_only_allow_delete") == "true":
                            logger.warning("Elasticsearch index 'chunks' is read-only")
                            return False
                except (OSError, ValueError, KeyError, TypeError) as e:
                    logger.debug("Elasticsearch index check skipped or index missing: %s", e)
                return True

            checks["elasticsearch"] = await elasticsearch_circuit.call_async(_ping_es)
    except (OSError, ConnectionError, TimeoutError, ValueError, TypeError):
        logger.exception("Elasticsearch check failed")
        checks["elasticsearch"] = False


async def _check_qdrant_ready(request: Request, checks: dict[str, bool]) -> None:
    """Проверка Qdrant, результат в checks['qdrant']."""
    vector_db_client = getattr(request.app.state, "vector_db_client", None)
    if not vector_db_client:
        logger.error("Qdrant client is not initialized in app.state")
        checks["qdrant"] = False
        return
    try:
        if qdrant_circuit.get_state() == CircuitState.OPEN:
            checks["qdrant"] = False
            logger.warning("Qdrant circuit breaker is OPEN")
        else:
            checks["qdrant"] = await qdrant_circuit.call_async(vector_db_client.ping)
    except (OSError, ConnectionError, TimeoutError, ValueError, TypeError):
        logger.exception("Qdrant check failed")
        checks["qdrant"] = False


def _check_celery_ready(checks: dict[str, bool]) -> None:
    """Проверка Celery worker, результат в checks['celery']."""
    try:
        if celery_circuit.get_state() == CircuitState.OPEN:
            checks["celery"] = False
            logger.warning("Celery circuit breaker is OPEN")
        else:
            from kirana.tasks.app import (
                celery_app,  # pylint: disable=import-outside-toplevel  # циклический импорт с API
            )

            def _ping_celery() -> bool:
                stats = celery_app.control.inspect(timeout=2.0).stats()
                return stats is not None and len(stats) > 0

            checks["celery"] = celery_circuit.call(_ping_celery)
    except (OSError, ConnectionError, TimeoutError, ValueError, TypeError, ImportError):
        logger.exception("Celery worker check failed")
        checks["celery"] = False


@router.get("/ready")
async def readiness_check(request: Request) -> JSONResponse:
    """Проверка готовности всех зависимостей (PostgreSQL, Elasticsearch,
    Qdrant, Celery).

    Returns
    -------
        JSONResponse: 200 OK (все готовы) или 503 Service Unavailable (кто-то не готов).
    """
    checks: dict[str, bool] = {
        "postgres": False,
        "elasticsearch": False,
        "qdrant": False,
        "celery": False,
    }
    await _check_postgres_ready(checks)
    await _check_elasticsearch_ready(request, checks)
    await _check_qdrant_ready(request, checks)
    _check_celery_ready(checks)

    all_ready = all(checks.values())
    status_code = status.HTTP_200_OK if all_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ready" if all_ready else "not_ready",
            "checks": checks,
        },
    )


@router.get("/live")
async def liveness_check() -> dict[str, str]:
    """Liveness check - проверяет, что приложение работает.
    Используется для Kubernetes liveness probe.
    """
    return {"status": "alive"}
