import logging
import uuid
from typing import Any, Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel as PydanticBaseModel
from sqlalchemy import delete, func, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase

from kirana.core.retry import retry_postgres
from kirana.database import schemas
from kirana.database.exceptions import DatabaseError, DuplicateError
from kirana.database.postgres import models

logger = logging.getLogger(__name__)

# Типы для Generic BaseRepository
ModelType = TypeVar("ModelType", bound=DeclarativeBase)
CreateSchemaType = TypeVar("CreateSchemaType", bound=PydanticBaseModel)
ReadSchemaType = TypeVar("ReadSchemaType", bound=PydanticBaseModel)
UpdateSchemaType = TypeVar("UpdateSchemaType", bound=PydanticBaseModel)

# --- Базовый класс ---


class BaseRepository(
    Generic[ModelType, CreateSchemaType, ReadSchemaType, UpdateSchemaType],
):
    """Базовый класс для репозиториев PostgreSQL с основными CRUD операциями.

    Оперирует DTO на входе/выходе и ORM моделями внутри.
    """

    model: type[ModelType]

    def __init__(self, session: AsyncSession):
        self.session = session
        if not hasattr(self, "model") or self.model is None:
            error_text = "Repository must define a 'model' attribute"
            raise NotImplementedError(error_text)

    # --- Приватные Хелперы (Опционально, можно вызывать методы схем напрямую) ---

    def _map_orm_to_dto(
        self,
        orm_instance: ModelType | None,
        dto_schema: type[ReadSchemaType],
    ) -> ReadSchemaType | None:
        """Преобразует экземпляр ORM модели в DTO схему."""
        if orm_instance is None:
            return None
        try:
            return dto_schema.model_validate(orm_instance)
        except Exception as e:
            error_text = f"Ошибка маппинга ORM в DTO для {self.model.__name__}: {orm_instance}."

            logger.exception(error_text)
            raise DatabaseError(error_text) from e

    def _map_orm_list_to_dto(
        self,
        orm_list: list[ModelType],
        dto_schema: type[ReadSchemaType],
    ) -> list[ReadSchemaType]:
        """Преобразует список экземпляров ORM модели в список DTO схем."""
        return [dto_schema.model_validate(item) for item in orm_list if item is not None]

    # --- Базовые Публичные Методы (Могут быть переопределены или расширены в подклассах) ---

    @retry_postgres(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def _create(self, *, data_in: CreateSchemaType) -> ModelType:
        """Базовая реализация создания ORM объекта."""
        # Безопасные операции вне try
        instance_data = data_in.model_dump(exclude_unset=True)

        try:
            instance = self.model(**instance_data)
            self.session.add(instance)
            await self.session.flush()  # Получаем ID и дефолты БД
            await self.session.refresh(instance)  # Обновляем объект всеми данными из БД
        except IntegrityError as e:
            error_text = f"Ошибка целостности БД при создании {self.model.__name__}"
            logger.warning("%s: %s", error_text, e)
            await self.session.rollback()
            raise DuplicateError(error_text) from e
        except SQLAlchemyError as e:
            error_text = f"Ошибка БД при создании {self.model.__name__}"
            logger.exception(error_text)
            await self.session.rollback()
            raise DatabaseError(error_text) from e

        # Логирование вне try-блока (безопасная операция)
        logger.debug("Создан экземпляр %s: %s", self.model.__name__, instance)

        return instance

    @retry_postgres(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def _get_orm_by_pk(self, *, pk_value: Any) -> ModelType | None:
        """Базовая реализация получения ORM объекта по первичному ключу."""
        try:
            pk_name = self.model.__mapper__.primary_key[0].name
            stmt = select(self.model).where(getattr(self.model, pk_name) == pk_value)
            result = await self.session.execute(stmt)

        except SQLAlchemyError as e:
            error_text = f"Ошибка БД при получении {self.model.__name__} по PK={pk_value}"
            logger.exception(error_text)
            raise DatabaseError(error_text) from e

        instance = result.scalars().one_or_none()
        if not instance:
            logger.debug(
                "Экземпляр %s по PK %s=%s не найден.",
                self.model.__name__,
                pk_name,
                pk_value,
            )
        return instance

    @retry_postgres(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def _list_orm(
        self,
        *,
        skip: int = 0,
        limit: int | None = 100,
    ) -> list[ModelType]:
        """Базовая реализация получения списка ORM объектов с пагинацией."""
        if limit is None or limit <= 0:
            logger.warning(
                "В функцию _list_orm был передан некорректный limit (None или <=0).",
            )
        try:
            pk_name = self.model.__mapper__.primary_key[0].name
            stmt = select(self.model).order_by(getattr(self.model, pk_name)).offset(skip)
            stmt = stmt.limit(limit)

            result = await self.session.execute(stmt)

        except SQLAlchemyError as e:
            error_text = f"Ошибка БД при получении списка {self.model.__name__}"
            logger.exception(error_text)
            raise DatabaseError(error_text) from e

        instances = list(result.scalars().all())
        logger.debug(
            "Получено %s экземпляров %s (skip=%s, limit=%s)",
            len(instances),
            self.model.__name__,
            skip,
            limit,
        )
        return instances


# --- Репозиторий для SourceDocument ---


class SourceDocumentRepository(
    BaseRepository[
        models.SourceDocument,
        schemas.SourceDocumentCreate,
        schemas.SourceDocumentRead,
        Any,
    ],
):  # Any для Update пока
    """Репозиторий для операций с SourceDocument."""

    model = models.SourceDocument
    read_schema = schemas.SourceDocumentRead  # Явно указываем схему для маппинга

    async def create(
        self,
        *,
        doc_in: schemas.SourceDocumentCreate,
    ) -> schemas.SourceDocumentRead:
        """Создает новую запись об исходном документе в БД."""
        orm_instance = await self._create(data_in=doc_in)
        return self.read_schema.model_validate(orm_instance)

    async def get(self, *, source_id: UUID) -> schemas.SourceDocumentRead | None:
        """Получает запись об исходном документе по его ID."""
        orm_instance = await self._get_orm_by_pk(pk_value=source_id)
        return self.read_schema.model_validate(orm_instance) if orm_instance else None

    async def list(
        self,
        *,
        skip: int = 0,
        limit: int | None = 100,
    ) -> list[schemas.SourceDocumentRead]:
        """Получает список исходных документов с пагинацией."""
        orm_list = await self._list_orm(skip=skip, limit=limit)
        return [self.read_schema.model_validate(item) for item in orm_list]

    async def count_by_status(self) -> dict[str, int]:
        """Считает документы по ``processing_status`` (GROUP BY в БД)."""
        try:
            stmt = select(self.model.processing_status, func.count()).group_by(
                self.model.processing_status,
            )
            result = await self.session.execute(stmt)
            return {
                str(status): count
                for status, count in result.all()
                if status is not None
            }
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при подсчёте документов по статусу")
            await self.session.rollback()
            msg = "Database error counting documents by status"
            raise DatabaseError(msg) from e

    async def update_status(
        self,
        *,
        source_id: UUID,
        status: str,
        error_message: str | None = None,
    ) -> schemas.SourceDocumentRead | None:
        """Обновляет статус обработки исходного документа."""
        try:
            stmt = (
                update(self.model)
                .where(self.model.source_id == source_id)
                .values(processing_status=status, error_message=error_message)
                .returning(self.model)  # Возвращаем обновленную строку
            )
            result = await self.session.execute(stmt)
            await self.session.flush()  # Применяем изменения в БД
            updated_orm_instance = result.scalars().one_or_none()

            if not updated_orm_instance:
                logger.warning(
                    "Документ %s не найден для обновления статуса.",
                    source_id,
                )
                return None

            logger.info("Обновлен статус документа %s на '%s'", source_id, status)
            return self.read_schema.model_validate(updated_orm_instance)

        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при обновлении статуса документа %s", source_id)
            await self.session.rollback()
            msg = f"Database error updating status for {source_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def update_indexing_status(
        self,
        *,
        source_id: UUID,
        indexing_status: str,
        indexing_error: str | None = None,
    ) -> schemas.SourceDocumentRead | None:
        """Обновляет статус индексации исходного документа."""
        try:
            values: dict[str, Any] = {
                "indexing_status": indexing_status,
                "indexing_updated_at": func.now(),
            }
            if indexing_error is not None:
                values["indexing_error"] = indexing_error
            stmt = (
                update(self.model)
                .where(self.model.source_id == source_id)
                .values(**values)
                .returning(self.model)
            )
            result = await self.session.execute(stmt)
            await self.session.flush()
            updated_orm_instance = result.scalars().one_or_none()
            if not updated_orm_instance:
                logger.warning(
                    "Документ %s не найден для обновления indexing_status.",
                    source_id,
                )
                return None
            logger.info(
                "Обновлен indexing_status документа %s на '%s'",
                source_id,
                indexing_status,
            )
            return self.read_schema.model_validate(updated_orm_instance)
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при обновлении indexing_status документа %s",
                source_id,
            )
            await self.session.rollback()
            msg = f"Database error updating indexing_status for {source_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def update_pipeline_stage(
        self,
        *,
        source_id: UUID,
        pipeline_stage: str | None,
    ) -> schemas.SourceDocumentRead | None:
        """Обновляет человекочитаемый этап пайплайна (для опроса статуса из API/UI)."""
        try:
            stmt = (
                update(self.model)
                .where(self.model.source_id == source_id)
                .values(pipeline_stage=pipeline_stage)
                .returning(self.model)
            )
            result = await self.session.execute(stmt)
            await self.session.flush()
            updated_orm_instance = result.scalars().one_or_none()
            if not updated_orm_instance:
                logger.warning(
                    "Документ %s не найден для обновления pipeline_stage.",
                    source_id,
                )
                return None
            logger.debug(
                "Обновлён pipeline_stage документа %s на %r",
                source_id,
                pipeline_stage,
            )
            return self.read_schema.model_validate(updated_orm_instance)
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при обновлении pipeline_stage документа %s",
                source_id,
            )
            await self.session.rollback()
            msg = f"Database error updating pipeline_stage for {source_id}"
            raise DatabaseError(msg) from e

    async def delete(self, *, source_id: UUID) -> schemas.SourceDocumentRead | None:
        """Удаляет исходный документ по ID.

        Returns
        -------
            DTO удаленного документа или None, если не найден.
        """
        try:
            orm_instance = await self._get_orm_by_pk(pk_value=source_id)
            if orm_instance is None:
                logger.warning("Документ %s не найден для удаления.", source_id)
                return None

            dto_to_return = self.read_schema.model_validate(orm_instance)

            await self.session.delete(orm_instance)
            await self.session.flush()

        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при удалении документа %s", source_id)
            await self.session.rollback()
            msg = f"Database error deleting source document {source_id}"
            raise DatabaseError(
                msg,
            ) from e

        logger.info("Удален документ %s", source_id)
        return dto_to_return


# --- Репозиторий для ProcessedDocument ---


class ProcessedDocumentRepository(
    BaseRepository[
        models.ProcessedDocument,
        schemas.ProcessedDocumentCreate,
        schemas.ProcessedDocumentRead,
        Any,
    ],
):  # Any для Update пока
    """Репозиторий для операций с ProcessedDocument."""

    model = models.ProcessedDocument
    read_schema = schemas.ProcessedDocumentRead

    async def create(
        self,
        *,
        doc_in: schemas.ProcessedDocumentCreate,
    ) -> schemas.ProcessedDocumentRead:
        """Создает запись об обработанном документе."""
        orm_instance = await self._create(data_in=doc_in)
        return self.read_schema.model_validate(orm_instance)

    async def get(
        self,
        *,
        processed_doc_id: UUID,
    ) -> schemas.ProcessedDocumentRead | None:
        """Получает запись об обработанном документе по его ID
        (processed_doc_id)."""
        orm_instance = await self._get_orm_by_pk(pk_value=processed_doc_id)
        return self.read_schema.model_validate(orm_instance) if orm_instance else None

    async def get_by_source_id(
        self,
        *,
        source_id: UUID,
    ) -> schemas.ProcessedDocumentRead | None:
        """Получает запись об обработанном документе по ID исходного
        документа."""
        try:
            stmt = select(self.model).where(self.model.source_id == source_id)
            result = await self.session.execute(stmt)
            instance = result.scalars().one_or_none()
            if instance:
                logger.debug(
                    "Найден ProcessedDocument по source_id %s: %s",
                    source_id,
                    instance,
                )
            else:
                logger.debug("ProcessedDocument по source_id %s не найден.", source_id)
            return self.read_schema.model_validate(instance) if instance else None
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении ProcessedDocument по source_id %s",
                source_id,
            )
            msg = (
                f"Database error occurred while fetching ProcessedDocument by source_id {source_id}"
            )
            raise DatabaseError(
                msg,
            ) from e

    async def list(
        self,
        *,
        skip: int = 0,
        limit: int | None = 100,
    ) -> list[schemas.ProcessedDocumentRead]:
        """Получает список обработанных документов с пагинацией."""
        orm_list = await self._list_orm(skip=skip, limit=limit)
        return [self.read_schema.model_validate(item) for item in orm_list]

    async def update(
        self,
        *,
        processed_doc_id: UUID,
        doc_update: schemas.ProcessedDocumentUpdate,
    ) -> schemas.ProcessedDocumentRead | None:
        """Частично обновляет ProcessedDocument по processed_doc_id."""
        values = doc_update.model_dump(exclude_unset=True)
        if not values:
            return await self.get(processed_doc_id=processed_doc_id)
        try:
            stmt = (
                update(self.model)
                .where(self.model.processed_doc_id == processed_doc_id)
                .values(**values)
                .returning(self.model)
            )
            result = await self.session.execute(stmt)
            updated = result.scalars().one_or_none()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при обновлении ProcessedDocument %s", processed_doc_id)
            await self.session.rollback()
            msg = f"Database error updating ProcessedDocument {processed_doc_id}"
            raise DatabaseError(msg) from e
        if updated is None:
            return None
        return self.read_schema.model_validate(updated)

    async def delete(self, *, processed_doc_id: UUID) -> schemas.ProcessedDocumentRead | None:
        """Удаляет ProcessedDocument по processed_doc_id."""
        try:
            orm_instance = await self._get_orm_by_pk(pk_value=processed_doc_id)
            if orm_instance is None:
                return None
            dto_to_return = self.read_schema.model_validate(orm_instance)
            await self.session.delete(orm_instance)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при удалении ProcessedDocument %s", processed_doc_id)
            await self.session.rollback()
            msg = f"Database error deleting ProcessedDocument {processed_doc_id}"
            raise DatabaseError(msg) from e
        return dto_to_return


# --- Репозиторий для StructuralUnit ---


class StructuralUnitRepository(
    BaseRepository[
        models.StructuralUnit,
        schemas.StructuralUnitCreate,
        schemas.StructuralUnitRead,
        Any,
    ],
):  # Any для Update пока
    """Репозиторий для операций со StructuralUnit."""

    model = models.StructuralUnit
    read_schema = schemas.StructuralUnitRead

    async def create(
        self,
        *,
        unit_in: schemas.StructuralUnitCreate,
    ) -> schemas.StructuralUnitRead:
        """Создает структурную единицу."""
        if not unit_in.processed_doc_id:
            msg = "processed_doc_id is required to create a StructuralUnit"
            raise ValueError(msg)
        orm_instance = await self._create(data_in=unit_in)
        return self.read_schema.model_validate(orm_instance)

    async def get(self, *, unit_id: UUID) -> schemas.StructuralUnitRead | None:
        """Получает структурную единицу по ее ID (unit_id)."""
        orm_instance = await self._get_orm_by_pk(pk_value=unit_id)
        return self.read_schema.model_validate(orm_instance) if orm_instance else None

    async def get_many_by_unit_ids(
        self,
        *,
        unit_ids: list[UUID],
    ) -> list[schemas.StructuralUnitRead]:
        """Получает структурные единицы по списку unit_id (для enrichment
        иерархического контекста)."""
        if not unit_ids:
            return []
        try:
            stmt = select(self.model).where(self.model.unit_id.in_(unit_ids))
            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при получении юнитов по списку unit_ids")
            msg = "Database error occurred while fetching units by unit_ids"
            raise DatabaseError(msg) from e

    async def list_by_document(
        self,
        *,
        processed_doc_id: UUID,
        skip: int = 0,
        limit: int | None = None,
    ) -> list[schemas.StructuralUnitRead]:
        """Получает все структурные единицы для документа с
        пагинацией/лимитом."""
        try:
            stmt = select(self.model).where(
                self.model.processed_doc_id == processed_doc_id,
            )
            stmt = stmt.order_by(self.model.sequence_order)  # Сортируем по порядку
            stmt = stmt.offset(skip)
            if limit is not None and limit > 0:
                stmt = stmt.limit(limit)

            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            logger.debug(
                "Получено %s юнитов для документа %s (skip=%s, limit=%s)",
                len(instances),
                processed_doc_id,
                skip,
                limit,
            )
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении списка юнитов для документа %s",
                processed_doc_id,
            )
            msg = f"Database error occurred while fetching units for document {processed_doc_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def get_hierarchy(
        self,
        *,
        processed_doc_id: UUID,
    ) -> list[schemas.StructuralUnitReadWithChildren]:
        """Возвращает дерево структурных единиц документа.

        Реализация строит дерево в памяти (без рекурсивного CTE), что
        подходит для умеренных объемов данных и упрощает сопровождение.
        """
        units = await self.list_by_document(processed_doc_id=processed_doc_id)
        nodes: dict[UUID, schemas.StructuralUnitReadWithChildren] = {}
        for u in units:
            nodes[u.unit_id] = schemas.StructuralUnitReadWithChildren.model_validate(u)

        roots: list[schemas.StructuralUnitReadWithChildren] = []
        for node in nodes.values():
            parent_id = node.parent_unit_id
            if parent_id and parent_id in nodes:
                nodes[parent_id].children.append(node)
            else:
                roots.append(node)

        # Сортируем корни и детей по sequence_order
        def sort_children(n: schemas.StructuralUnitReadWithChildren) -> None:
            n.children.sort(key=lambda x: x.sequence_order)
            for c in n.children:
                sort_children(c)

        roots.sort(key=lambda x: x.sequence_order)
        for r in roots:
            sort_children(r)
        return roots

    async def bulk_create(
        self,
        *,
        units_in: list[schemas.StructuralUnitCreate],
    ) -> list[schemas.StructuralUnitRead]:
        """Эффективно создает несколько структурных единиц, используя bulk
        insert.

        Возвращает созданные объекты (если поддерживается диалектом и
        настроено). ПРИМЕЧАНИЕ: Порядок возвращенных DTO может не
        совпадать с порядком входных DTO.
        """
        if not units_in:
            return []

        # Преобразуем список DTO в список словарей для bulk insert
        values_to_insert = [unit.model_dump() for unit in units_in]

        try:
            # Используем insert().returning() для PostgreSQL для получения созданных ID и данных
            stmt = pg_insert(self.model).values(values_to_insert).returning(self.model)
            result = await self.session.execute(stmt)
            # flush НЕ нужен после execute для insert().returning()
            # commit выполняется контекстным менеджером сессии

            created_orms = list(result.scalars().all())
            logger.info("Bulk-создано %s структурных единиц.", len(created_orms))

            # Возвращаем созданные объекты как DTO
            return [self.read_schema.model_validate(orm) for orm in created_orms]

        except IntegrityError as e:
            logger.warning("Ошибка целостности БД при bulk-создании структурных единиц: %s", e)
            await self.session.rollback()
            msg = f"Duplicate error during bulk create of structural units: {e}"
            raise DuplicateError(msg) from e
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при bulk-создании структурных единиц")
            await self.session.rollback()
            msg = "Database error occurred during bulk create of structural units"
            raise DatabaseError(msg) from e

    # TODO(maintainer): Реализовать получение иерархии (например, с использованием CTE)
    # async def get_hierarchy(self, *, processed_doc_id: UUID) -> List[schemas.StructuralUnitReadWithChildren]:
    #    # Потребуется другая DTO схема с полем 'children'
    #    raise NotImplementedError

    async def update(
        self,
        *,
        unit_id: UUID,
        unit_update: schemas.StructuralUnitUpdate,
    ) -> schemas.StructuralUnitRead | None:
        """Частично обновляет StructuralUnit по unit_id."""
        values = unit_update.model_dump(exclude_unset=True)
        if not values:
            return await self.get(unit_id=unit_id)
        try:
            stmt = (
                update(self.model)
                .where(self.model.unit_id == unit_id)
                .values(**values)
                .returning(self.model)
            )
            result = await self.session.execute(stmt)
            updated = result.scalars().one_or_none()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при обновлении StructuralUnit %s", unit_id)
            await self.session.rollback()
            msg = f"Database error updating StructuralUnit {unit_id}"
            raise DatabaseError(msg) from e
        if updated is None:
            return None
        return self.read_schema.model_validate(updated)

    async def delete(self, *, unit_id: UUID) -> schemas.StructuralUnitRead | None:
        """Удаляет StructuralUnit по unit_id."""
        try:
            orm_instance = await self._get_orm_by_pk(pk_value=unit_id)
            if orm_instance is None:
                return None
            dto_to_return = self.read_schema.model_validate(orm_instance)
            await self.session.delete(orm_instance)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при удалении StructuralUnit %s", unit_id)
            await self.session.rollback()
            msg = f"Database error deleting StructuralUnit {unit_id}"
            raise DatabaseError(msg) from e
        return dto_to_return


# --- Репозиторий для Chunk ---


class ChunkRepository(
    BaseRepository[models.Chunk, schemas.ChunkCreate, schemas.ChunkRead, Any],
):  # Any для Update пока
    """Репозиторий для операций с метаданными Chunk."""

    model = models.Chunk
    read_schema = schemas.ChunkRead

    async def create(self, *, chunk_in: schemas.ChunkCreate) -> schemas.ChunkRead:
        """Создает одну запись метаданных чанка."""
        if not chunk_in.unit_id or not chunk_in.processed_doc_id:
            msg = "unit_id and processed_doc_id are required to create a Chunk"
            raise ValueError(
                msg,
            )
        orm_instance = await self._create(data_in=chunk_in)
        return self.read_schema.model_validate(orm_instance)

    async def bulk_create(
        self,
        *,
        chunks_in: list[schemas.ChunkCreate],
    ) -> list[schemas.ChunkRead]:
        """Эффективно создает несколько записей метаданных чанков, используя
        bulk insert.

        Возвращает созданные объекты (если поддерживается диалектом и
        настроено). ПРИМЕЧАНИЕ: Порядок возвращенных DTO может не
        совпадать с порядком входных DTO.
        """
        if not chunks_in:
            return []

        # Преобразуем список DTO в список словарей для bulk insert
        values_to_insert = [chunk.model_dump() for chunk in chunks_in]

        try:
            # Используем insert().returning() для PostgreSQL для получения созданных ID и данных
            stmt = pg_insert(self.model).values(values_to_insert).returning(self.model)
            result = await self.session.execute(stmt)
            # flush НЕ нужен после execute для insert().returning()
            # commit выполняется контекстным менеджером сессии

            created_orms = list(result.scalars().all())
            logger.info("Bulk-создано %s чанков.", len(created_orms))

            # Возвращаем созданные объекты как DTO
            return [self.read_schema.model_validate(orm) for orm in created_orms]

        except IntegrityError as e:
            logger.warning("Ошибка целостности БД при bulk-создании чанков: %s", e)
            await self.session.rollback()
            msg = "Failed to bulk create chunks due to integrity error."
            raise DuplicateError(
                msg,
            ) from e
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при bulk-создании чанков")
            await self.session.rollback()
            msg = "Database error occurred during bulk chunk creation."
            raise DatabaseError(
                msg,
            ) from e

    async def get(self, *, chunk_id: UUID) -> schemas.ChunkRead | None:
        """Получает метаданные чанка по его ID (chunk_id)."""
        orm_instance = await self._get_orm_by_pk(pk_value=chunk_id)
        return self.read_schema.model_validate(orm_instance) if orm_instance else None

    async def get_chunks_by_unit_sequence_pairs(
        self,
        pairs: list[tuple[UUID, int]],
    ) -> list[schemas.ChunkRead]:
        """Возвращает метаданные чанков по списку пар (unit_id,
        sequence_order_in_unit).

        Текст чанков в PG не хранится — его нужно получать из ES по
        chunk_id.
        """
        if not pairs:
            return []
        try:
            stmt = select(self.model).where(
                tuple_(
                    self.model.unit_id,
                    self.model.sequence_order_in_unit,
                ).in_(pairs),
            )
            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при get_chunks_by_unit_sequence_pairs")
            msg = "Database error in get_chunks_by_unit_sequence_pairs"
            raise DatabaseError(
                msg,
            ) from e

    async def list_by_unit(
        self,
        *,
        unit_id: UUID,
        skip: int = 0,
        limit: int | None = None,
    ) -> list[schemas.ChunkRead]:
        """Получает метаданные всех чанков для указанного юнита с
        пагинацией."""
        try:
            stmt = select(self.model).where(self.model.unit_id == unit_id)
            stmt = stmt.order_by(
                self.model.sequence_order_in_unit,
            )  # Сортируем по порядку внутри юнита
            stmt = stmt.offset(skip)
            if limit is not None and limit > 0:
                stmt = stmt.limit(limit)

            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            logger.debug(
                "Получено %s чанков для юнита %s (skip=%s, limit=%s)",
                len(instances),
                unit_id,
                skip,
                limit,
            )
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при получении списка чанков для юнита %s", unit_id)
            msg = f"Database error occurred while fetching chunks for unit {unit_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def list_by_document(
        self,
        *,
        processed_doc_id: UUID,
        skip: int = 0,
        limit: int | None = None,
    ) -> list[schemas.ChunkRead]:
        """Получает метаданные всех чанков для указанного документа с
        пагинацией."""
        try:
            # Используем денормализованное поле processed_doc_id для прямого запроса
            stmt = select(self.model).where(
                self.model.processed_doc_id == processed_doc_id,
            )
            stmt = stmt.offset(skip)
            if limit is not None and limit > 0:
                stmt = stmt.limit(limit)

            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            logger.debug(
                "Получено %s чанков для документа %s (skip=%s, limit=%s)",
                len(instances),
                processed_doc_id,
                skip,
                limit,
            )
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении списка чанков для документа %s",
                processed_doc_id,
            )
            msg = f"Database error occurred while fetching chunks for document {processed_doc_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def filter_chunk_ids_for_document(
        self,
        *,
        processed_doc_id: UUID,
        chunk_ids: list[UUID],
    ) -> list[UUID]:
        """Возвращает подмножество chunk_ids, существующих у документа, порядок как во входе."""
        if not chunk_ids:
            return []
        ordered_unique = list(dict.fromkeys(chunk_ids))
        try:
            stmt = select(self.model.chunk_id).where(
                self.model.processed_doc_id == processed_doc_id,
                self.model.chunk_id.in_(ordered_unique),
            )
            result = await self.session.execute(stmt)
            found: set[UUID] = {row[0] for row in result.all()}
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при filter_chunk_ids_for_document")
            msg = "Database error in filter_chunk_ids_for_document"
            raise DatabaseError(msg) from e
        return [cid for cid in ordered_unique if cid in found]

    async def update(
        self,
        *,
        chunk_id: UUID,
        chunk_update: schemas.ChunkUpdate,
    ) -> schemas.ChunkRead | None:
        """Частично обновляет Chunk по chunk_id."""
        values = chunk_update.model_dump(exclude_unset=True)
        if not values:
            return await self.get(chunk_id=chunk_id)
        try:
            stmt = (
                update(self.model)
                .where(self.model.chunk_id == chunk_id)
                .values(**values)
                .returning(self.model)
            )
            result = await self.session.execute(stmt)
            updated = result.scalars().one_or_none()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при обновлении Chunk %s", chunk_id)
            await self.session.rollback()
            msg = f"Database error updating Chunk {chunk_id}"
            raise DatabaseError(msg) from e
        if updated is None:
            return None
        return self.read_schema.model_validate(updated)

    async def delete(self, *, chunk_id: UUID) -> schemas.ChunkRead | None:
        """Удаляет Chunk по chunk_id."""
        try:
            orm_instance = await self._get_orm_by_pk(pk_value=chunk_id)
            if orm_instance is None:
                return None
            dto_to_return = self.read_schema.model_validate(orm_instance)
            await self.session.delete(orm_instance)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при удалении Chunk %s", chunk_id)
            await self.session.rollback()
            msg = f"Database error deleting Chunk {chunk_id}"
            raise DatabaseError(msg) from e
        return dto_to_return


# --- Репозиторий для NamedEntityMention ---


class NamedEntityMentionRepository(
    BaseRepository[
        models.NamedEntityMention,
        schemas.NamedEntityMentionCreate,
        schemas.NamedEntityMentionRead,
        Any,
    ],
):  # Any для Update пока
    """Репозиторий для операций с NamedEntityMention."""

    model = models.NamedEntityMention
    read_schema = schemas.NamedEntityMentionRead
    _MAX_INSERT_ROWS_PER_BATCH = 3000

    async def create(
        self,
        *,
        mention_in: schemas.NamedEntityMentionCreate,
    ) -> schemas.NamedEntityMentionRead:
        """Создает одну запись именованной сущности."""
        if not mention_in.chunk_id:
            msg = "chunk_id is required to create a NamedEntityMention"
            raise ValueError(msg)
        orm_instance = await self._create(data_in=mention_in)
        return self.read_schema.model_validate(orm_instance)

    async def bulk_create(
        self,
        *,
        mentions_in: list[schemas.NamedEntityMentionCreate],
    ) -> list[schemas.NamedEntityMentionRead]:
        """Эффективно создает несколько записей именованных сущностей.

        Возвращает DTO созданных записей.
        """
        if not mentions_in:
            return []

        values_to_insert = [mention.model_dump() for mention in mentions_in]
        created_orms: list[models.NamedEntityMention] = []

        try:
            # asyncpg limits bind params (~32767), so we split very large INSERTs.
            for start in range(0, len(values_to_insert), self._MAX_INSERT_ROWS_PER_BATCH):
                part = values_to_insert[start : start + self._MAX_INSERT_ROWS_PER_BATCH]
                stmt = pg_insert(self.model).values(part).returning(self.model)
                result = await self.session.execute(stmt)
                created_orms.extend(result.scalars().all())
            logger.info("Bulk-создано %s именованных сущностей.", len(created_orms))
            return [self.read_schema.model_validate(orm) for orm in created_orms]
        except IntegrityError as e:
            # Часто это может быть ошибка FK, если chunk_id не существует
            logger.warning("Ошибка целостности БД при bulk-создании сущностей: %s", e)
            await self.session.rollback()
            msg = "Failed to bulk create mentions due to integrity error (invalid chunk_id?)."
            raise DuplicateError(
                msg,
            ) from e
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при bulk-создании сущностей")
            await self.session.rollback()
            msg = "Database error occurred during bulk mention creation."
            raise DatabaseError(
                msg,
            ) from e

    async def list_by_chunk(
        self,
        *,
        chunk_id: UUID,
    ) -> list[schemas.NamedEntityMentionRead]:
        """Получает все сущности для указанного чанка."""
        try:
            stmt = select(self.model).where(self.model.chunk_id == chunk_id)
            # Опционально добавить сортировку, например, по start_offset_in_chunk
            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            logger.debug("Получено %s сущностей для чанка %s", len(instances), chunk_id)
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при получении списка сущностей для чанка %s", chunk_id)
            msg = f"Database error occurred while fetching mentions for chunk {chunk_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def list_by_document(
        self,
        *,
        processed_doc_id: UUID,
        entity_type: str | None = None,
    ) -> list[schemas.NamedEntityMentionRead]:
        """Получает все сущности для документа, опционально фильтруя по типу.

        Использует JOIN с таблицей Chunks.
        """
        try:
            stmt = (
                select(self.model)
                .join(models.Chunk)
                .where(models.Chunk.processed_doc_id == processed_doc_id)
            )

            # Добавляем фильтр по типу сущности, если он указан
            if entity_type:
                stmt = stmt.where(self.model.entity_type == entity_type)

            result = await self.session.execute(stmt)

        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении списка сущностей для документа %s",
                processed_doc_id,
            )
            msg = f"Database error occurred while fetching mentions for document {processed_doc_id}"
            raise DatabaseError(
                msg,
            ) from e
        instances = list(result.scalars().all())
        filter_desc = f" (type: {entity_type})" if entity_type else ""
        logger.debug(
            "Получено %s сущностей для документа %s%s",
            len(instances),
            processed_doc_id,
            filter_desc,
        )
        return [self.read_schema.model_validate(item) for item in instances]

    async def list_chunk_ids_for_entity_filter(
        self,
        *,
        processed_doc_id: UUID,
        entity_ids: list[UUID],
        match: str,
        max_chunks: int,
    ) -> tuple[list[UUID], bool]:
        """Чанки документа по фильтру сущностей (mentions с непустым entity_id).

        match:
            ``any`` — хотя бы одна из сущностей в чанке;
            ``all`` — все перечисленные сущности в одном чанке.

        Returns:
            (chunk_ids, truncated): не более ``max_chunks``; truncated если больше лимита.
        """
        entity_ids_dedup = list(dict.fromkeys(entity_ids))
        if not entity_ids_dedup:
            msg = "entity_ids must contain at least one UUID"
            raise ValueError(msg)
        if match not in ("any", "all"):
            msg = "match must be 'any' or 'all'"
            raise ValueError(msg)

        fetch_limit = max_chunks + 1
        order_clause = (
            models.StructuralUnit.sequence_order,
            models.Chunk.sequence_order_in_unit,
            self.model.chunk_id,
        )

        try:
            if match == "any":
                stmt = (
                    select(self.model.chunk_id)
                    .distinct()
                    .join(models.Chunk, models.Chunk.chunk_id == self.model.chunk_id)
                    .join(
                        models.StructuralUnit,
                        models.StructuralUnit.unit_id == models.Chunk.unit_id,
                    )
                    .where(
                        models.Chunk.processed_doc_id == processed_doc_id,
                        self.model.entity_id.isnot(None),
                        self.model.entity_id.in_(entity_ids_dedup),
                    )
                    .order_by(*order_clause)
                    .limit(fetch_limit)
                )
            else:
                n_entities = len(entity_ids_dedup)
                co_chunks = (
                    select(self.model.chunk_id)
                    .join(models.Chunk, models.Chunk.chunk_id == self.model.chunk_id)
                    .where(
                        models.Chunk.processed_doc_id == processed_doc_id,
                        self.model.entity_id.isnot(None),
                        self.model.entity_id.in_(entity_ids_dedup),
                    )
                    .group_by(self.model.chunk_id)
                    .having(func.count(func.distinct(self.model.entity_id)) == n_entities)
                ).subquery("entity_all_chunks")
                stmt = (
                    select(co_chunks.c.chunk_id)
                    .join(models.Chunk, models.Chunk.chunk_id == co_chunks.c.chunk_id)
                    .join(
                        models.StructuralUnit,
                        models.StructuralUnit.unit_id == models.Chunk.unit_id,
                    )
                    .where(models.StructuralUnit.processed_doc_id == processed_doc_id)
                    .order_by(
                        models.StructuralUnit.sequence_order,
                        models.Chunk.sequence_order_in_unit,
                        co_chunks.c.chunk_id,
                    )
                    .limit(fetch_limit)
                )
            result = await self.session.execute(stmt)
            rows = [row[0] for row in result.all()]
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при list_chunk_ids_for_entity_filter")
            msg = "Database error in list_chunk_ids_for_entity_filter"
            raise DatabaseError(msg) from e

        truncated = len(rows) > max_chunks
        return (rows[:max_chunks] if truncated else rows, truncated)

    async def delete_by_document(self, *, processed_doc_id: UUID) -> int:
        """Удаляет все NamedEntityMention для документа.

        Возвращает число удалённых строк.
        """
        try:
            chunk_ids_subq = (
                select(models.Chunk.chunk_id).where(models.Chunk.processed_doc_id == processed_doc_id)
            )
            stmt = delete(self.model).where(self.model.chunk_id.in_(chunk_ids_subq))
            result = await self.session.execute(stmt)
            await self.session.flush()
            deleted = int(getattr(result, "rowcount", 0) or 0)
            logger.info("Удалено %s именованных сущностей для документа %s", deleted, processed_doc_id)
            return deleted
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при удалении именованных сущностей для документа %s",
                processed_doc_id,
            )
            await self.session.rollback()
            msg = f"Database error deleting mentions by document {processed_doc_id}"
            raise DatabaseError(msg) from e

    async def delete(self, *, mention_id: UUID) -> schemas.NamedEntityMentionRead | None:
        """Удаляет NamedEntityMention по mention_id."""
        try:
            orm_instance = await self._get_orm_by_pk(pk_value=mention_id)
            if orm_instance is None:
                return None
            dto_to_return = self.read_schema.model_validate(orm_instance)
            await self.session.delete(orm_instance)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при удалении NamedEntityMention %s", mention_id)
            await self.session.rollback()
            msg = f"Database error deleting NamedEntityMention {mention_id}"
            raise DatabaseError(msg) from e
        return dto_to_return

    async def get_distinct_entity_types(self) -> list[str]:
        """Получает список уникальных типов сущностей из базы данных."""
        try:
            stmt = select(self.model.entity_type).distinct()
            result = await self.session.execute(stmt)
            entity_types = [row[0] for row in result.all() if row[0] is not None]
            logger.debug("Получено %s уникальных типов сущностей", len(entity_types))
            return sorted(entity_types)
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при получении уникальных типов сущностей")
            msg = "Database error occurred while fetching distinct entity types"
            raise DatabaseError(msg) from e

    async def get_aggregated_entities_for_unit(
        self,
        *,
        unit_id: UUID,
    ) -> list[schemas.AggregatedEntityMention]:
        """Агрегирует сущности для структурной единицы и всех её дочерних
        единиц.

        Рекурсивно собирает сущности из всех дочерних единиц и их чанков,
        дедуплицирует их по (entity_text, entity_type) и возвращает с информацией
        о количестве упоминаний и списке chunk_id, где они найдены.

        Args:
            unit_id: ID структурной единицы

        Returns:
            Список агрегированных сущностей с информацией о множественных упоминаниях
        """
        try:
            # 1. Получаем все дочерние единицы рекурсивно
            # Используем рекурсивный CTE для обхода дерева

            # Базовый случай: сама единица
            base = (
                select(models.StructuralUnit.unit_id)
                .where(models.StructuralUnit.unit_id == unit_id)
                .cte(name="unit_tree", recursive=True)
            )

            # Рекурсивная часть: дочерние единицы
            recursive = select(models.StructuralUnit.unit_id).where(
                models.StructuralUnit.parent_unit_id == base.c.unit_id,
            )

            # Объединяем
            unit_tree = base.union_all(recursive)

            # Выполняем рекурсивный запрос
            unit_ids_result = await self.session.execute(select(unit_tree.c.unit_id))
            all_unit_ids = [row[0] for row in unit_ids_result.all()]

            if not all_unit_ids:
                logger.debug("Единица %s не найдена или не имеет дочерних единиц", unit_id)
                return []

            # 2. Получаем все чанки для этих единиц
            chunks_stmt = select(models.Chunk.chunk_id).where(
                models.Chunk.unit_id.in_(all_unit_ids),
            )
            chunks_result = await self.session.execute(chunks_stmt)
            chunk_ids = [row[0] for row in chunks_result.all()]

            if not chunk_ids:
                logger.debug("Не найдено чанков для единицы %s и её дочерних единиц", unit_id)
                return []

            # 3. Получаем все сущности из этих чанков
            mentions_stmt = select(self.model).where(self.model.chunk_id.in_(chunk_ids))
            mentions_result = await self.session.execute(mentions_stmt)
            all_mentions = [
                self.read_schema.model_validate(m) for m in mentions_result.scalars().all()
            ]

            if not all_mentions:
                logger.debug("Не найдено сущностей для единицы %s", unit_id)
                return []

            # 4. Агрегируем и дедуплицируем сущности
            # Ключ агрегации: (entity_text, entity_type)
            # Собираем информацию о всех упоминаниях
            aggregated: dict[tuple[str, str], dict[str, Any]] = {}

            for mention in all_mentions:
                key = (mention.entity_text, mention.entity_type)

                if key not in aggregated:
                    aggregated[key] = {
                        "entity_text": mention.entity_text,
                        "entity_type": mention.entity_type,
                        "chunk_ids": set(),
                        "confidence_scores": [],
                        "ner_models": set(),
                    }

                aggregated[key]["chunk_ids"].add(mention.chunk_id)
                if mention.confidence_score is not None:
                    aggregated[key]["confidence_scores"].append(mention.confidence_score)
                if mention.ner_model_used:
                    aggregated[key]["ner_models"].add(mention.ner_model_used)

            # 5. Преобразуем в результат
            result = []
            for key, data in aggregated.items():
                mention_count = len(
                    [m for m in all_mentions if (m.entity_text, m.entity_type) == key],
                )
                avg_confidence = (
                    sum(data["confidence_scores"]) / len(data["confidence_scores"])
                    if data["confidence_scores"]
                    else None
                )
                ner_model = next(iter(data["ner_models"])) if len(data["ner_models"]) == 1 else None

                result.append(
                    schemas.AggregatedEntityMention(
                        entity_text=data["entity_text"],
                        entity_type=data["entity_type"],
                        mention_count=mention_count,
                        chunk_ids=sorted(data["chunk_ids"]),
                        avg_confidence_score=avg_confidence,
                        ner_model_used=ner_model,
                    ),
                )

            logger.debug(
                "Агрегировано %s уникальных сущностей для единицы %s (из %s упоминаний)",
                len(result),
                unit_id,
                len(all_mentions),
            )
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при агрегации сущностей для единицы %s", unit_id)
            msg = f"Database error occurred while aggregating entities for unit {unit_id}"
            raise DatabaseError(msg) from e
        return result


# --- Репозиторий для InternalLink ---


class InternalLinkRepository(
    BaseRepository[
        models.InternalLink,
        schemas.InternalLinkCreate,
        schemas.InternalLinkRead,
        Any,
    ],
):  # Any для Update пока
    """Репозиторий для операций с InternalLink."""

    model = models.InternalLink
    read_schema = schemas.InternalLinkRead

    async def create(self, *, link_in: schemas.InternalLinkCreate) -> schemas.InternalLinkRead:
        """Создает одну внутреннюю ссылку.

        Проверка на link_in.source_chunk_id != link_in.target_chunk_id
        выполняется на уровне DTO Pydantic схемы
        (schemas.InternalLinkCreate) и в CHECK constraint базы данных.
        """
        if not link_in.source_chunk_id or not link_in.target_chunk_id:
            msg = "source_chunk_id and target_chunk_id are required to create an InternalLink"
            raise ValueError(
                msg,
            )
        try:
            orm_instance = await self._create(data_in=link_in)
            return self.read_schema.model_validate(orm_instance)
        except DuplicateError:
            # Если сработал CHECK constraint (хотя IntegrityError может быть более общим)
            logger.warning(
                "Ошибка при создании InternalLink: возможно, source=target или другая ошибка целостности.",
            )
            raise  # Пробрасываем оригинальное исключение DuplicateError из _create
            # (или можно специфичное типа ConstraintViolationError если ловить подробнее)

    async def bulk_create(
        self,
        *,
        links_in: list[schemas.InternalLinkCreate],
    ) -> list[schemas.InternalLinkRead]:
        """Эффективно создает несколько внутренних ссылок."""
        # Дополнительная проверка на source==target на уровне Python перед отправкой в БД
        # (хотя CHECK constraint в БД тоже есть)
        for link in links_in:
            if link.source_chunk_id == link.target_chunk_id:
                msg = (
                    f"Invalid InternalLink data: source_chunk_id ({link.source_chunk_id}) "
                    f"cannot be equal to target_chunk_id."
                )
                raise ValueError(
                    msg,
                )

        values_to_insert = [link.model_dump() for link in links_in]

        try:
            stmt = pg_insert(self.model).values(values_to_insert).returning(self.model)
            result = await self.session.execute(stmt)
        except IntegrityError as e:
            error_text = "Ошибка целостности БД при bulk-создании ссылок"
            logger.warning("%s: %s", error_text, e)
            await self.session.rollback()
            raise DuplicateError(error_text) from e
        except SQLAlchemyError as e:
            error_text = "Ошибка БД при bulk-создании ссылок"
            logger.exception("%s", error_text)
            await self.session.rollback()
            raise DatabaseError(error_text) from e

        created_orms = list(result.scalars().all())
        logger.info("Bulk-создано %s внутренних ссылок.", len(created_orms))
        return [self.read_schema.model_validate(orm) for orm in created_orms]

    async def list_by_source_chunk(
        self,
        *,
        source_chunk_id: UUID,
    ) -> list[schemas.InternalLinkRead]:
        """Получает все ссылки, исходящие из данного чанка."""
        try:
            stmt = select(self.model).where(
                self.model.source_chunk_id == source_chunk_id,
            )
            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            logger.debug(
                "Получено %s исходящих ссылок для чанка %s",
                len(instances),
                source_chunk_id,
            )
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении исходящих ссылок для чанка %s",
                source_chunk_id,
            )
            msg = f"Database error fetching outgoing links for chunk {source_chunk_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def list_by_target_chunk(
        self,
        *,
        target_chunk_id: UUID,
    ) -> list[schemas.InternalLinkRead]:
        """Получает все ссылки, указывающие на данный чанк."""
        try:
            stmt = select(self.model).where(
                self.model.target_chunk_id == target_chunk_id,
            )
            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            logger.debug(
                "Получено %s входящих ссылок для чанка %s",
                len(instances),
                target_chunk_id,
            )
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении входящих ссылок для чанка %s",
                target_chunk_id,
            )
            msg = f"Database error fetching incoming links for chunk {target_chunk_id}"
            raise DatabaseError(
                msg,
            ) from e

    async def delete(self, *, link_id: UUID) -> schemas.InternalLinkRead | None:
        """Удаляет InternalLink по link_id."""
        try:
            orm_instance = await self._get_orm_by_pk(pk_value=link_id)
            if orm_instance is None:
                return None
            dto_to_return = self.read_schema.model_validate(orm_instance)
            await self.session.delete(orm_instance)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при удалении InternalLink %s", link_id)
            await self.session.rollback()
            msg = f"Database error deleting InternalLink {link_id}"
            raise DatabaseError(msg) from e
        return dto_to_return


class NerEntityCategoryRepository(
    BaseRepository[
        models.NerEntityCategory,
        schemas.NerEntityCategoryCreate,
        schemas.NerEntityCategoryRead,
        schemas.NerEntityCategoryUpdate,
    ],
):
    """Репозиторий для операций с категориями NER."""

    model = models.NerEntityCategory
    read_schema = schemas.NerEntityCategoryRead

    async def create(
        self,
        *,
        category_in: schemas.NerEntityCategoryCreate,
    ) -> schemas.NerEntityCategoryRead:
        """Создает новую категорию NER."""
        orm_instance = await self._create(data_in=category_in)
        return self.read_schema.model_validate(orm_instance)

    async def get_active_categories(self) -> list[schemas.NerEntityCategoryRead]:
        """Получает список всех активных категорий NER."""
        try:
            stmt = (
                select(self.model)
                .where(self.model.is_active.is_(True))
                .order_by(self.model.category_name)
            )
            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            logger.debug("Получено %s активных категорий NER", len(instances))
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при получении активных категорий NER")
            msg = "Database error fetching active NER categories"
            raise DatabaseError(msg) from e

    async def get_category_names(self, *, active_only: bool = True) -> list[str]:
        """Получает список названий категорий (для использования в NER)."""
        try:
            stmt = select(self.model.category_name)
            if active_only:
                stmt = stmt.where(self.model.is_active.is_(True))
            stmt = stmt.order_by(self.model.category_name)
            result = await self.session.execute(stmt)
            names = list(result.scalars().all())
            logger.debug("Получено %s названий категорий NER", len(names))
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при получении названий категорий NER")
            msg = "Database error fetching NER category names"
            raise DatabaseError(msg) from e
        return names

    async def get_by_name(
        self,
        *,
        category_name: str,
    ) -> schemas.NerEntityCategoryRead | None:
        """Получает категорию по имени."""
        try:
            stmt = select(self.model).where(self.model.category_name == category_name)
            result = await self.session.execute(stmt)
            instance = result.scalar_one_or_none()
            if instance is None:
                return None
            return self.read_schema.model_validate(instance)
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при получении категории по имени %s", category_name)
            msg = f"Database error fetching category by name {category_name}"
            raise DatabaseError(msg) from e

    async def list(
        self,
        *,
        skip: int = 0,
        limit: int | None = 100,
    ) -> list[schemas.NerEntityCategoryRead]:
        """Получает список категорий NER с пагинацией (для API)."""
        orm_list = await self._list_orm(skip=skip, limit=limit)
        return [self.read_schema.model_validate(item) for item in orm_list]

    async def get(
        self,
        *,
        category_id: UUID,
    ) -> schemas.NerEntityCategoryRead | None:
        """Получает категорию NER по ID (для API)."""
        orm_instance = await self._get_orm_by_pk(pk_value=category_id)
        return self.read_schema.model_validate(orm_instance) if orm_instance else None

    async def update(
        self,
        *,
        category_id: UUID,
        data_in: schemas.NerEntityCategoryUpdate,
    ) -> schemas.NerEntityCategoryRead | None:
        """Обновляет категорию NER по ID (для API)."""
        values = data_in.model_dump(exclude_unset=True)
        if not values:
            return await self.get(category_id=category_id)
        try:
            stmt = (
                update(self.model)
                .where(self.model.category_id == category_id)
                .values(**values)
                .returning(self.model)
            )
            result = await self.session.execute(stmt)
            updated = result.scalars().one_or_none()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при обновлении категории NER %s", category_id)
            await self.session.rollback()
            msg = f"Database error updating NER category {category_id}"
            raise DatabaseError(msg) from e
        if updated is None:
            return None
        return self.read_schema.model_validate(updated)

    async def delete(
        self,
        *,
        category_id: UUID,
    ) -> schemas.NerEntityCategoryRead | None:
        """Удаляет категорию NER по ID (для API)."""
        try:
            orm_instance = await self._get_orm_by_pk(pk_value=category_id)
            if orm_instance is None:
                return None
            dto_to_return = self.read_schema.model_validate(orm_instance)
            await self.session.delete(orm_instance)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при удалении категории NER %s", category_id)
            await self.session.rollback()
            msg = f"Database error deleting NER category {category_id}"
            raise DatabaseError(msg) from e
        return dto_to_return


class EntityRepository(
    BaseRepository[
        models.Entity,
        schemas.EntityCreate,
        schemas.EntityRead,
        Any,
    ],
):  # Any для Update пока
    """Репозиторий для операций с каноническими сущностями (Entity)."""

    model = models.Entity
    read_schema = schemas.EntityRead

    async def create(
        self,
        *,
        data_in: schemas.EntityCreate,
    ) -> schemas.EntityRead:
        """Создаёт каноническую сущность в БД."""
        orm_instance = await self._create(data_in=data_in)
        return self.read_schema.model_validate(orm_instance)

    async def get_by_canonical_name(
        self,
        *,
        processed_doc_id: UUID,
        canonical_name: str,
    ) -> schemas.EntityRead | None:
        """Находит сущность по каноническому имени в документе."""
        try:
            stmt = select(self.model).where(
                self.model.processed_doc_id == processed_doc_id,
                self.model.canonical_name == canonical_name,
            )
            result = await self.session.execute(stmt)
            instance = result.scalar_one_or_none()
            if instance is None:
                return None
            return self.read_schema.model_validate(instance)
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении сущности по canonical_name '%s' в документе %s",
                canonical_name,
                processed_doc_id,
            )
            msg = f"Database error fetching entity by canonical_name {canonical_name}"
            raise DatabaseError(
                msg,
            ) from e

    async def list_by_document(
        self,
        *,
        processed_doc_id: UUID,
        entity_type: str | None = None,
    ) -> list[schemas.EntityRead]:
        """Получает все канонические сущности для документа, опционально
        фильтруя по типу."""
        try:
            stmt = select(self.model).where(self.model.processed_doc_id == processed_doc_id)
            if entity_type:
                stmt = stmt.where(self.model.entity_type == entity_type)
            stmt = stmt.order_by(self.model.canonical_name)
            result = await self.session.execute(stmt)
            instances = list(result.scalars().all())
            filter_desc = f" (type: {entity_type})" if entity_type else ""
            logger.debug(
                "Получено %s канонических сущностей для документа %s%s",
                len(instances),
                processed_doc_id,
                filter_desc,
            )
            return [self.read_schema.model_validate(item) for item in instances]
        except SQLAlchemyError as e:
            logger.exception(
                "Ошибка БД при получении списка канонических сущностей для документа %s",
                processed_doc_id,
            )
            msg = f"Database error occurred while fetching entities for document {processed_doc_id}"
            raise DatabaseError(
                msg,
            ) from e


class FandomWikiRepository:
    """Персистенция артефактов слоя фандом-вики (Phase A/B/C)."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_chunk_extraction(
        self,
        *,
        processed_doc_id: UUID,
        chunk_id: UUID,
        schema_version: str,
        model_id: str,
        payload: dict[str, Any],
        status: str,
        error: str | None = None,
    ) -> None:
        try:
            ins = pg_insert(models.FandomWikiChunkExtraction).values(
                processed_doc_id=processed_doc_id,
                chunk_id=chunk_id,
                schema_version=schema_version,
                model_id=model_id,
                payload=payload,
                status=status,
                error=error,
            )
            stmt = ins.on_conflict_do_update(
                index_elements=["processed_doc_id", "chunk_id"],
                set_={
                    "schema_version": ins.excluded.schema_version,
                    "model_id": ins.excluded.model_id,
                    "payload": ins.excluded.payload,
                    "status": ins.excluded.status,
                    "error": ins.excluded.error,
                    "updated_at": func.now(),
                },
            )
            await self.session.execute(stmt)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при upsert fandom_wiki_chunk_extractions")
            await self.session.rollback()
            raise DatabaseError("Database error upserting fandom wiki chunk extraction") from e

    async def list_chunk_extractions_for_document(
        self,
        *,
        processed_doc_id: UUID,
        status: str | None = "ok",
    ) -> list[models.FandomWikiChunkExtraction]:
        try:
            stmt = select(models.FandomWikiChunkExtraction).where(
                models.FandomWikiChunkExtraction.processed_doc_id == processed_doc_id,
            )
            if status is not None:
                stmt = stmt.where(models.FandomWikiChunkExtraction.status == status)
            stmt = stmt.order_by(models.FandomWikiChunkExtraction.chunk_id)
            result = await self.session.execute(stmt)
            return list(result.scalars().all())
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при чтении fandom_wiki_chunk_extractions")
            raise DatabaseError("Database error listing fandom wiki chunk extractions") from e

    async def upsert_entity_merged(
        self,
        *,
        processed_doc_id: UUID,
        entity_id: UUID,
        schema_version: str,
        model_id: str,
        payload: dict[str, Any],
    ) -> None:
        try:
            ins = pg_insert(models.FandomWikiEntityMerged).values(
                processed_doc_id=processed_doc_id,
                entity_id=entity_id,
                schema_version=schema_version,
                model_id=model_id,
                payload=payload,
            )
            stmt = ins.on_conflict_do_update(
                index_elements=["processed_doc_id", "entity_id"],
                set_={
                    "schema_version": ins.excluded.schema_version,
                    "model_id": ins.excluded.model_id,
                    "payload": ins.excluded.payload,
                    "updated_at": func.now(),
                },
            )
            await self.session.execute(stmt)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при upsert fandom_wiki_entity_merged")
            await self.session.rollback()
            raise DatabaseError("Database error upserting fandom wiki entity merged") from e

    async def get_entity_merged(
        self,
        *,
        processed_doc_id: UUID,
        entity_id: UUID,
    ) -> models.FandomWikiEntityMerged | None:
        try:
            stmt = select(models.FandomWikiEntityMerged).where(
                models.FandomWikiEntityMerged.processed_doc_id == processed_doc_id,
                models.FandomWikiEntityMerged.entity_id == entity_id,
            )
            result = await self.session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при чтении fandom_wiki_entity_merged")
            raise DatabaseError("Database error fetching fandom wiki entity merged") from e

    async def list_entity_merged_for_document(
        self,
        *,
        processed_doc_id: UUID,
    ) -> list[models.FandomWikiEntityMerged]:
        try:
            stmt = (
                select(models.FandomWikiEntityMerged)
                .where(models.FandomWikiEntityMerged.processed_doc_id == processed_doc_id)
                .order_by(models.FandomWikiEntityMerged.entity_id)
            )
            result = await self.session.execute(stmt)
            return list(result.scalars().all())
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при списке fandom_wiki_entity_merged")
            raise DatabaseError("Database error listing fandom wiki entity merged") from e

    async def upsert_entity_draft(
        self,
        *,
        processed_doc_id: UUID,
        entity_id: UUID,
        schema_version: str,
        model_id: str,
        payload: dict[str, Any],
    ) -> None:
        try:
            ins = pg_insert(models.FandomWikiEntityDraft).values(
                processed_doc_id=processed_doc_id,
                entity_id=entity_id,
                schema_version=schema_version,
                model_id=model_id,
                payload=payload,
            )
            stmt = ins.on_conflict_do_update(
                index_elements=["processed_doc_id", "entity_id"],
                set_={
                    "schema_version": ins.excluded.schema_version,
                    "model_id": ins.excluded.model_id,
                    "payload": ins.excluded.payload,
                    "updated_at": func.now(),
                },
            )
            await self.session.execute(stmt)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при upsert fandom_wiki_entity_drafts")
            await self.session.rollback()
            raise DatabaseError("Database error upserting fandom wiki entity draft") from e

    async def get_entity_draft(
        self,
        *,
        processed_doc_id: UUID,
        entity_id: UUID,
    ) -> models.FandomWikiEntityDraft | None:
        try:
            stmt = select(models.FandomWikiEntityDraft).where(
                models.FandomWikiEntityDraft.processed_doc_id == processed_doc_id,
                models.FandomWikiEntityDraft.entity_id == entity_id,
            )
            result = await self.session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при чтении fandom_wiki_entity_drafts")
            raise DatabaseError("Database error fetching fandom wiki entity draft") from e

    async def list_entity_drafts_for_document(
        self,
        *,
        processed_doc_id: UUID,
    ) -> list[models.FandomWikiEntityDraft]:
        try:
            stmt = (
                select(models.FandomWikiEntityDraft)
                .where(models.FandomWikiEntityDraft.processed_doc_id == processed_doc_id)
                .order_by(models.FandomWikiEntityDraft.entity_id)
            )
            result = await self.session.execute(stmt)
            return list(result.scalars().all())
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при списке fandom_wiki_entity_drafts")
            raise DatabaseError("Database error listing fandom wiki entity drafts") from e

    async def list_all_entity_drafts(self) -> list[models.FandomWikiEntityDraft]:
        """Все сохранённые черновики (для массовой публикации в MediaWiki)."""
        try:
            stmt = (
                select(models.FandomWikiEntityDraft)
                .order_by(
                    models.FandomWikiEntityDraft.processed_doc_id,
                    models.FandomWikiEntityDraft.entity_id,
                )
            )
            result = await self.session.execute(stmt)
            return list(result.scalars().all())
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при полном списке fandom_wiki_entity_drafts")
            raise DatabaseError("Database error listing all fandom wiki entity drafts") from e


class DocumentOntologyRepository:
    """Персистенция O0/O_d для документа."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_entity_schemas_batch(
        self,
        *,
        processed_doc_id: UUID,
        schema_version: str,
        model_id: str,
        schemas: list[Any],
        status: str = "ok",
    ) -> None:
        from kirana.fandom_wiki.ontology_schemas import EntityOntologySchema

        try:
            for sch in schemas:
                if not isinstance(sch, EntityOntologySchema):
                    continue
                payload = sch.model_dump(mode="json")
                ins = pg_insert(models.DocumentOntologyEntitySchema).values(
                    processed_doc_id=processed_doc_id,
                    entity_id=sch.entity_id,
                    schema_version=schema_version,
                    model_id=model_id,
                    payload=payload,
                    status=status,
                )
                stmt = ins.on_conflict_do_update(
                    index_elements=["processed_doc_id", "entity_id"],
                    set_={
                        "schema_version": ins.excluded.schema_version,
                        "model_id": ins.excluded.model_id,
                        "payload": ins.excluded.payload,
                        "status": ins.excluded.status,
                        "updated_at": func.now(),
                    },
                )
                await self.session.execute(stmt)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при upsert document_ontology_entity_schemas")
            await self.session.rollback()
            raise DatabaseError("Database error upserting document ontology entity schemas") from e

    async def upsert_document_ontology(
        self,
        *,
        processed_doc_id: UUID,
        schema_version: str,
        model_id_o0: str,
        model_id_o1: str | None,
        payload: dict[str, Any],
    ) -> None:
        try:
            ins = pg_insert(models.DocumentOntologyRecord).values(
                processed_doc_id=processed_doc_id,
                schema_version=schema_version,
                model_id_o0=model_id_o0,
                model_id_o1=model_id_o1,
                payload=payload,
            )
            stmt = ins.on_conflict_do_update(
                index_elements=["processed_doc_id"],
                set_={
                    "schema_version": ins.excluded.schema_version,
                    "model_id_o0": ins.excluded.model_id_o0,
                    "model_id_o1": ins.excluded.model_id_o1,
                    "payload": ins.excluded.payload,
                    "updated_at": func.now(),
                },
            )
            await self.session.execute(stmt)
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при upsert document_ontologies")
            await self.session.rollback()
            raise DatabaseError("Database error upserting document ontology") from e

    async def get_document_ontology(
        self,
        *,
        processed_doc_id: UUID,
    ) -> models.DocumentOntologyRecord | None:
        try:
            stmt = select(models.DocumentOntologyRecord).where(
                models.DocumentOntologyRecord.processed_doc_id == processed_doc_id,
            )
            result = await self.session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при чтении document_ontologies")
            raise DatabaseError("Database error fetching document ontology") from e


class GlossaryRepository:
    """Персистенция глоссария документа (cold + опционально LLM)."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_document_glossary(  # noqa: PLR0913
        self,
        *,
        processed_doc_id: UUID,
        source_id: UUID | None,
        params: dict[str, Any],
        cold_schema: str,
        llm_schema: str | None,
        model_id: str | None,
        status: str,
        error: str | None,
        entries: list[dict[str, Any]],
    ) -> UUID:
        run_id = uuid.uuid4()
        try:
            await self.session.execute(
                delete(models.DocumentGlossaryRun).where(
                    models.DocumentGlossaryRun.processed_doc_id == processed_doc_id,
                ),
            )
            run = models.DocumentGlossaryRun(
                glossary_run_id=run_id,
                processed_doc_id=processed_doc_id,
                source_id=source_id,
                params=params,
                cold_schema=cold_schema,
                llm_schema=llm_schema,
                model_id=model_id,
                status=status,
                error=error,
            )
            self.session.add(run)
            await self.session.flush()
            for row in entries:
                self.session.add(
                    models.DocumentGlossaryEntry(
                        entry_id=uuid.uuid4(),
                        glossary_run_id=run_id,
                        processed_doc_id=processed_doc_id,
                        norm_key=str(row["norm_key"]),
                        classification=str(row["classification"]),
                        headword_display=str(row["headword_display"]),
                        definition=str(row["definition"]),
                        morphology=row.get("morphology"),
                        examples=list(row.get("examples") or []),
                        surface_forms=row.get("surface_forms"),
                        provenance=row.get("provenance"),
                    ),
                )
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при записи document_glossary")
            await self.session.rollback()
            raise DatabaseError("Database error replacing document glossary") from e
        else:
            return run_id


class GlobalEntityCatalogRepository:
    """Персистенция снимка глобального каталога сущностей (coref global_catalog_first)."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_document_global_entity_catalog(
        self,
        *,
        processed_doc_id: UUID,
        schema_version: str,
        model_id: str | None,
        raw_ner_stats: list[dict[str, Any]],
        llm_catalog_response: dict[str, Any],
        pre_merge_entities: list[dict[str, Any]],
        merged_entities: list[dict[str, Any]],
    ) -> None:
        try:
            result = await self.session.execute(
                select(models.DocumentGlobalEntityCatalog).where(
                    models.DocumentGlobalEntityCatalog.processed_doc_id == processed_doc_id,
                ),
            )
            row = result.scalar_one_or_none()
            if row is None:
                self.session.add(
                    models.DocumentGlobalEntityCatalog(
                        processed_doc_id=processed_doc_id,
                        schema_version=schema_version,
                        model_id=model_id,
                        raw_ner_stats=raw_ner_stats,
                        llm_catalog_response=llm_catalog_response,
                        pre_merge_entities=pre_merge_entities,
                        merged_entities=merged_entities,
                    ),
                )
            else:
                row.schema_version = schema_version
                row.model_id = model_id
                row.raw_ner_stats = raw_ner_stats
                row.llm_catalog_response = llm_catalog_response
                row.pre_merge_entities = pre_merge_entities
                row.merged_entities = merged_entities
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.exception("Ошибка БД при записи document_global_entity_catalog")
            await self.session.rollback()
            raise DatabaseError("Database error upserting document global entity catalog") from e
