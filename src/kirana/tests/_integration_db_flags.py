"""Флаги: нужна ли сессии pytest реальная схема Postgres (create_all / drop_all)."""

from __future__ import annotations

import pytest

from kirana.config.settings import settings


def session_needs_postgres_ddl(request: pytest.FixtureRequest) -> bool:
    """True, если в сессии есть тесты, которым нужны таблицы в тестовой БД."""
    if not settings.run_integration_tests:
        return False

    should_skip = False
    has_api_integration = False
    has_rag_integration = False
    has_processing_integration = False
    has_database_tests = False

    if hasattr(request, "session") and request.session:
        for item in request.session.items:
            item_path = str(item.fspath) if hasattr(item, "fspath") and item.fspath else ""
            if "tests/database" in item_path:
                has_database_tests = True
            if hasattr(item, "keywords") and "integration" in item.keywords:
                if "tests/processing" in item_path:
                    has_processing_integration = True
                if "tests/api" in item_path:
                    has_api_integration = True
                if "tests/rag" in item_path:
                    has_rag_integration = True
            if hasattr(item, "keywords") and "skip_db_setup" in item.keywords:
                if not has_processing_integration and not has_database_tests:
                    should_skip = True

    if (
        should_skip
        and not has_processing_integration
        and not has_database_tests
        and not has_api_integration
        and not has_rag_integration
    ):
        return False
    return True
