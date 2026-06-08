"""Единая логика URL тестовой БД из kirana.config.settings."""

from __future__ import annotations

from kirana.config.settings import settings


def resolved_test_database_url() -> str:
    """TEST_DATABASE_URL или postgres_url/database_url с суффиксом ``_test`` к имени БД."""
    if settings.test_database_url:
        return settings.test_database_url
    default_db_url = settings.database_url or settings.postgres_url
    parts = default_db_url.split("/")
    db_name = parts[-1]
    if "?" in db_name:
        db_name_part, params = db_name.split("?", 1)
        test_db_name = f"{db_name_part}_test?{params}"
    else:
        test_db_name = f"{db_name}_test"
    parts[-1] = test_db_name
    return "/".join(parts)
