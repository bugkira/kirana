# conftest для processing тестов
# Для integration тестов в processing нужны фикстуры БД
import contextlib
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

# Импортируем модели для создания таблиц
from kirana.config.settings import settings
from kirana.database.postgres.models import Base
from kirana.database.postgres.repositories import SourceDocumentRepository

from kirana.tests._integration_db_flags import session_needs_postgres_ddl
from kirana.tests._test_database_url import resolved_test_database_url


# По умолчанию интеграционные processing-тесты (с реальной БД) выключены.
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:  # noqa: ARG001
    if settings.run_integration_tests:
        return
    skip_integration = pytest.mark.skip(
        reason="Integration tests require external services. Set RUN_INTEGRATION_TESTS=1 to enable."
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


# Фикстуры для integration тестов в processing
@pytest.fixture(scope="session")
def test_db_url() -> str:
    """Возвращает URL для тестовой базы данных."""
    return resolved_test_database_url()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def test_engine(
    request: pytest.FixtureRequest,
    test_db_url: str,
) -> AsyncGenerator[AsyncEngine, None]:
    """Создает асинхронный движок SQLAlchemy для тестовой БД (схема — на том же движке)."""
    apply_ddl = session_needs_postgres_ddl(request)
    engine = create_async_engine(test_db_url, echo=False, poolclass=NullPool)
    if apply_ddl:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    try:
        yield engine
    finally:
        if apply_ddl:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.suppress(RuntimeError, Exception):
                await engine.dispose()


@pytest_asyncio.fixture(loop_scope="session")
async def db_session(test_engine: AsyncEngine) -> AsyncGenerator[AsyncSession, None]:
    """Предоставляет асинхронную сессию SQLAlchemy для одного теста."""
    session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    async with session_factory() as session:
        try:
            yield session
        finally:
            await session.rollback()
            await session.close()


@pytest.fixture()
def source_doc_repo(db_session: AsyncSession) -> SourceDocumentRepository:
    """Предоставляет экземпляр SourceDocumentRepository."""
    return SourceDocumentRepository(session=db_session)
