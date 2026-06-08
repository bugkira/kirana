# tests/database/postgres/conftest.py

from collections.abc import (
    AsyncGenerator,  # Импортируем для аннотаций
    Generator,
)
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio  # Импортируем, чтобы использовать асинхронные фикстуры pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool  # Используем NullPool для тестов

from kirana.config.settings import settings
from kirana.database.exceptions import DatabaseError
from kirana.tests._test_database_url import resolved_test_database_url

if not settings.run_integration_tests:
    pytest.skip(
        "Database integration tests require external services. Set RUN_INTEGRATION_TESTS=1 to enable.",
        allow_module_level=True,
    )

# Импортируем нашу базу из моделей (важно, чтобы ее можно было импортировать)
from kirana.database.postgres.models import Base
from kirana.database.postgres.repositories import (
    ChunkRepository,
    InternalLinkRepository,
    NamedEntityMentionRepository,
    ProcessedDocumentRepository,
    SourceDocumentRepository,
    StructuralUnitRepository,
)
from kirana.tests._integration_db_flags import session_needs_postgres_ddl

# --- Конфигурация ---
# event_loop фикстура определена в корневом conftest.py


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """URL тестовой БД из settings."""
    return resolved_test_database_url()
    # ВАЖНО: Убедитесь, что база данных с именем *_test существует в вашем PostgreSQL!
    # Ее нужно создать вручную: CREATE DATABASE rag_db_test;


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def test_engine(
    request: pytest.FixtureRequest,
    test_db_url: str,
) -> AsyncGenerator[AsyncEngine, None]:
    """
    Создает асинхронный движок SQLAlchemy для тестовой БД.
    Схема поднимается и снимается на том же движке (см. session_needs_postgres_ddl).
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
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                await engine.dispose()
            except (RuntimeError, Exception):
                pass


@pytest_asyncio.fixture(loop_scope="session")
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
def processed_doc_repo_fixture(db_session: AsyncSession) -> ProcessedDocumentRepository:
    from kirana.database.postgres.repositories import ProcessedDocumentRepository

    return ProcessedDocumentRepository(session=db_session)


@pytest.fixture()
def structural_unit_repo_fixture(db_session: AsyncSession) -> StructuralUnitRepository:
    from kirana.database.postgres.repositories import StructuralUnitRepository

    return StructuralUnitRepository(session=db_session)


@pytest.fixture()
def chunk_repo_fixture(db_session: AsyncSession) -> ChunkRepository:
    from kirana.database.postgres.repositories import ChunkRepository

    return ChunkRepository(session=db_session)


@pytest.fixture()
def mention_repo_fixture(db_session: AsyncSession) -> NamedEntityMentionRepository:
    from kirana.database.postgres.repositories import NamedEntityMentionRepository

    return NamedEntityMentionRepository(session=db_session)


@pytest.fixture()
def link_repo_fixture(db_session: AsyncSession) -> InternalLinkRepository:
    from kirana.database.postgres.repositories import InternalLinkRepository

    return InternalLinkRepository(session=db_session)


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
