import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

# Получаем логгер
logger = logging.getLogger(__name__)


class DatabaseSessionManager:
    """Управляет соединением с базой данных PostgreSQL и предоставляет сессии.

    Использует паттерн Singleton (через инстанс на уровне модуля) для
    обеспечения единственного экземпляра engine и фабрики сессий.
    """

    def __init__(self) -> None:
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None
        logger.info("Экземпляр DatabaseSessionManager создан.")

    def init(
        self,
        db_url: str,
        pool_size: int = 10,
        max_overflow: int = 20,
        *,
        echo_sql: bool = False,
    ) -> None:
        """Инициализирует асинхронный движок и фабрику сессий SQLAlchemy.

        Должна вызываться один раз при старте приложения.

        Args:
        -----
            db_url: URL для подключения к базе данных.
            echo_sql: Логировать SQL-запросы.
            pool_size: Размер пула соединений.
            max_overflow: Максимальное количество дополнительных соединений.

        Raises:
        -------
            RuntimeError: Если менеджер уже был инициализирован.
            Exception: Если произошла ошибка при инициализации движка или фабрики.
        """
        if self._session_factory is not None:
            # Предотвращаем повторную инициализацию
            logger.warning("DatabaseSessionManager уже был инициализирован.")
            msg = "DatabaseSessionManager has already been initialized."
            raise RuntimeError(msg)

        try:
            logger.info("Инициализация движка SQLAlchemy...")
            self._engine = create_async_engine(
                db_url,
                echo=echo_sql,
                pool_size=pool_size,
                max_overflow=max_overflow,
                pool_pre_ping=True,
            )

            self._session_factory = async_sessionmaker(
                bind=self._engine,
                class_=AsyncSession,
                expire_on_commit=False,
                autoflush=False,
            )
            logger.info("Фабрика сессий SQLAlchemy успешно инициализирована.")
        except Exception:
            logger.exception("Ошибка при инициализации SQLAlchemy")
            # Важно сбросить состояние в случае ошибки инициализации
            self._engine = None
            self._session_factory = None
            raise

    @asynccontextmanager
    async def get_session(self) -> AsyncIterator[AsyncSession]:
        """Предоставляет асинхронную сессию SQLAlchemy через контекстный
        менеджер.

        Гарантирует закрытие сессии и обрабатывает базовые исключения транзакций.

        Yields
        ------
            AsyncSession: Активная асинхронная сессия.

        Raises
        ------
            RuntimeError: Если менеджер не был инициализирован перед вызовом.
            SQLAlchemyError: При ошибке во время коммита/работы с сессией.
        """
        if self._session_factory is None:
            logger.error(
                "Менеджер сессий не инициализирован. Вызовите 'init()' перед получением сессии.",
            )
            msg = "DatabaseSessionManager is not initialized."
            raise RuntimeError(msg)

        session: AsyncSession = self._session_factory()
        logger.debug("Сессия БД получена: %s", id(session))
        try:
            yield session
            await session.commit()
            logger.debug("Транзакция сессии [%s] успешно закоммичена.", id(session))
        except SQLAlchemyError:
            logger.exception(
                "Ошибка SQLAlchemy в сессии [%s], выполняется откат...",
                id(session),
            )
            await session.rollback()
            raise  # Перебрасываем ошибку для обработки выше
        except Exception:
            logger.exception(
                "Неожиданная ошибка в сессии [%s], выполняется откат...",
                id(session),
            )
            await session.rollback()
            raise  # Перебрасываем ошибку для обработки выше
        finally:
            await session.close()
            logger.debug("Сессия БД [%s] закрыта.", id(session))

    async def close(self) -> None:
        """Корректно закрывает пул соединений движка SQLAlchemy."""
        if self._engine is None:
            logger.warning(
                "Попытка закрыть неинициализированный или уже закрытый движок БД.",
            )
            return

        logger.info("Закрытие движка SQLAlchemy...")
        await self._engine.dispose()
        self._engine = None
        self._session_factory = None  # Сбрасываем и фабрику сессий
        logger.info("Движок SQLAlchemy закрыт.")


# --- Создание единственного экземпляра менеджера ---
# Этот экземпляр будет импортироваться другими частями приложения
# и использоваться для инициализации БД при старте и для получения сессий.
db_session_manager = DatabaseSessionManager()

# --- Опциональный хелпер для FastAPI зависимости (может быть в другом месте) ---
# async def get_db() -> AsyncIterator[AsyncSession]:
#     async with db_session_manager.get_session() as session:
#         yield session
