"""Сквозной MVP-тест против живого API (опционально).

Запуск только при ``kirana_mvp_e2e`` в .env (KIRANA_MVP_E2E=1) и поднятых
сервисах (API, Celery, БД, ES, Qdrant, LLM).

  KIRANA_MVP_E2E=1 poetry run pytest src/kirana/tests/integration/test_mvp_e2e_api.py -v

Путь к FB2 на хосте vs в Docker:

- В ``docker-compose`` том ``src/kirana/library`` смонтирован в ``/app/src/kirana/library``.
- Хелпер сам пробует хостовый путь к golden и затем ``/app/src/kirana/library/raw/<имя>``.
- Для одного запроса с хостовым абсолютным путём задайте в ``.env`` рядом с compose::

    INGEST_FILEPATH_HOST_PREFIX=/абсолютный/корень/репозитория
    INGEST_FILEPATH_CONTAINER_PREFIX=/app

  (тогда API валидирует файл по пути внутри контейнера; см. ``ProcessDocumentRequest``).

- Явный путь только внутри контейнера: ``kirana_mvp_docker_filepath`` (KIRANA_MVP_DOCKER_FILEPATH).

Наблюдаемый e2e (HTTP + проверки PostgreSQL; опционально ES/Qdrant):

  KIRANA_MVP_E2E=1 KIRANA_MVP_E2E_OBSERVABLE=1 poetry run pytest ... -k observable

Переменные: docs/TESTING_GUIDE.md (раздел MVP E2E).

Пошаговые замеры: ``kirana_mvp_e2e_timing`` (KIRANA_MVP_E2E_TIMING=1), вывод в stderr.

LM Studio / LLM: эмбеддинги в Celery идут через **локальный** sentence-transformers
(загрузка модели может занять много минут) — в логах LM Studio этого не будет.
HTTP к LLM в воркере — только на шагах coreference и суммаризации чанков (после
векторизации), если ``LLM_PROVIDER`` в окружении **worker** указывает на ваш сервер
и ``_create_llm()`` не вернул ``None``. Запрос RAG в конце теста идёт в **API**,
не в worker — смотрите настройки LLM у процесса API.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kirana.config.settings import settings
from kirana.tests.integration._mvp_e2e_helpers import (
    assert_rag_response_observable,
    mvp_process_payload,
    run_observable_e2e,
    run_process_poll_rag,
)

pytestmark = pytest.mark.integration


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent.parent.parent


def _golden_fb2() -> Path:
    return _repo_root() / "src" / "kirana" / "library" / "raw" / "mvp_golden.fb2"


@pytest.fixture()
def api_base() -> str:
    return settings.kirana_mvp_api_base.rstrip("/")


def _mvp_fb2_filepath() -> str:
    p = settings.kirana_mvp_fb2_path.strip()
    if p:
        return p
    return str(_golden_fb2().resolve())


@pytest.mark.skipif(not settings.kirana_mvp_e2e, reason="Set KIRANA_MVP_E2E=1 to run live MVP e2e")
def test_mvp_process_status_rag(api_base: str) -> None:
    golden = _golden_fb2()
    if not golden.is_file():
        pytest.skip(f"Golden FB2 missing: {golden}")

    filepath = _mvp_fb2_filepath()
    _source_id, _status, rag_body = run_process_poll_rag(api_base, mvp_process_payload(filepath))
    # Если включён fan-out в реальном API, требуем следы fan-out в источниках.
    require_fanout = bool(getattr(settings, "rag_enable_query_fanout", False))
    assert_rag_response_observable(rag_body, require_fanout=require_fanout)


@pytest.mark.skipif(not settings.kirana_mvp_e2e, reason="Set KIRANA_MVP_E2E=1 to run live MVP e2e")
@pytest.mark.skipif(
    not settings.kirana_mvp_e2e_observable,
    reason="Set KIRANA_MVP_E2E_OBSERVABLE=1 for PG/ES/Qdrant observable checks",
)
def test_mvp_e2e_observable(api_base: str) -> None:
    golden = _golden_fb2()
    if not golden.is_file():
        pytest.skip(f"Golden FB2 missing: {golden}")

    filepath = _mvp_fb2_filepath()
    run_observable_e2e(api_base, filepath)
