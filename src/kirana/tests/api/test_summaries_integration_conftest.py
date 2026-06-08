# conftest для integration тестов
# Переопределяем test_engine и create_drop_tables для integration тестов
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from kirana.database.postgres.models import Base
from kirana.tests._test_database_url import resolved_test_database_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool


@pytest.fixture()
def test_db_url() -> str:
    """URL тестовой БД из settings."""
    return resolved_test_database_url()


@pytest_asyncio.fixture(scope="function")
async def integration_test_engine(test_db_url: str) -> AsyncGenerator[AsyncEngine, None]:
    """
    Создает асинхронный движок SQLAlchemy для тестовой БД.
    Использует function scope для integration тестов, чтобы избежать конфликта с event loop.
    """
    engine = create_async_engine(test_db_url, echo=False, poolclass=NullPool)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture(scope="function", autouse=True)
async def create_drop_tables(integration_test_engine: AsyncEngine) -> AsyncGenerator[None, None]:
    """
    Создает таблицы перед тестом и удаляет их после.
    Использует function scope для integration тестов.
    """
    async with integration_test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with integration_test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture(scope="function")
async def db_session(integration_test_engine: AsyncEngine) -> AsyncGenerator:
    """Сессия БД для integration тестов."""
    from sqlalchemy.ext.asyncio import async_sessionmaker

    session_factory = async_sessionmaker(
        integration_test_engine,
        expire_on_commit=False,
    )
    async with session_factory() as session:
        yield session
