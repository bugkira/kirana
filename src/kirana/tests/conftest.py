from collections.abc import (
    AsyncGenerator,
    Generator,
)
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool  # Используем NullPool для тестов

from kirana.database.exceptions import DatabaseError

# Импортируем нашу базу из моделей (важно, чтобы ее можно было импортировать)
from kirana.database.postgres.models import Base

# Импортируем репозитории, которые хотим протестировать
from kirana.database.postgres.repositories import SourceDocumentRepository

from kirana.tests._integration_db_flags import session_needs_postgres_ddl
from kirana.tests._test_database_url import resolved_test_database_url

# Event loop: см. asyncio_default_* в pyproject.toml; sync-тесты с asyncio.run() на
# MainThread ломают session loop — см. например test_chain.invoke в отдельном потоке.


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """
    URL тестовой БД из settings (TEST_DATABASE_URL или postgres_url/database_url + ``_test``).
    """
    return resolved_test_database_url()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def test_engine(
    request: pytest.FixtureRequest,
    test_db_url: str,
) -> AsyncGenerator[AsyncEngine, None]:
    """
    Создает асинхронный движок SQLAlchemy для тестовой БД.
    При интеграционных прогонах поднимает и снимает схему на том же движке (без второго пула / event loop).
    """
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
        await engine.dispose()


def pytest_collection_modifyitems(config, items):
    """Помечаем тесты, которые не требуют БД, чтобы пропустить DDL в test_engine."""
    for item in items:
        if hasattr(item, "fspath") and item.fspath:
            test_path = str(item.fspath)
            # Тесты, которые не требуют БД
            if any(path in test_path for path in ["tests/api", "tests/core", "tests/processing"]):
                # Проверяем, не является ли это integration тестом в API
                is_api_integration = (
                    hasattr(item, "keywords")
                    and "integration" in item.keywords
                    and "tests/api" in test_path
                )
                if not is_api_integration:
                    # Помечаем тест, чтобы пропустить DDL (см. session_needs_postgres_ddl)
                    item.add_marker(pytest.mark.skip_db_setup)


@pytest_asyncio.fixture(loop_scope="session")  # та же петля, что у session test_engine
async def db_session(test_engine: AsyncEngine) -> AsyncGenerator[AsyncSession, None]:
    """
    Function-scoped фикстура: предоставляет асинхронную сессию SQLAlchemy
    для одного теста. Гарантирует откат транзакции после теста.
    """
    session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,  # Стандартно для async сессий
        autoflush=False,
    )
    async with session_factory() as session:
        # Начинаем транзакцию явно (хотя обычно начинается при первом запросе)
        # чтобы гарантировать возможность отката даже если тест ничего не делал с БД
        try:
            yield session
        finally:
            # Откат после каждого теста для изоляции
            await session.rollback()
            await session.close()  # Закрываем сессию


# --- Фикстуры для Репозиториев (Пример) ---
# Эти фикстуры будут инстанцировать репозитории, используя сессию db_session


@pytest.fixture()
def source_doc_repo(db_session: AsyncSession) -> SourceDocumentRepository:
    """Предоставляет экземпляр SourceDocumentRepository."""
    from kirana.database.postgres.repositories import SourceDocumentRepository

    return SourceDocumentRepository(session=db_session)


# TODO: Добавить аналогичные фикстуры для других репозиториев по мере необходимости...


@pytest.fixture()
def source_doc_repo_mock_db_error(
    db_session: AsyncSession,
) -> Generator[SourceDocumentRepository]:
    """
    Создает экземпляр SourceDocumentRepository и мокает его метод 'create',
    чтобы он выбрасывал DatabaseError.
    """

    repo_instance = SourceDocumentRepository(session=db_session)

    with patch.object(
        repo_instance,
        "create",  # Имя метода, которое мы хотим мокнуть, как строка
        new_callable=AsyncMock,  # Говорим, что это асинхронный метод
        side_effect=DatabaseError("Mocked DB error on create (via patch.object)"),
    ):  # Переменная mocked_create_method теперь содержит мок
        yield repo_instance  # Передаем экземпляр с мокнутым методом в тест
