# tests/processing/steps/test_storage_step.py

import copy
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock  # Добавляем call
from uuid import UUID, uuid4

import pytest

from kirana.database import schemas as db_schemas
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.exceptions import DatabaseError  # Для имитации ошибок
from kirana.database.postgres.repositories import ChunkRepository
from kirana.database.qdrant.client import VectorDBClient
from kirana.database.qdrant.models import ChunkPayload, VectorPoint

# Импортируем модели, DTO, репозитории/клиенты, исключения
from kirana.processing.common.models import ProcessedDocContext, TextFragment
from kirana.processing.exceptions import ProcessingError, StorageError

# Импортируем тестируемую функцию
from kirana.processing.steps.storage_step import save_processed_data

if TYPE_CHECKING:
    from kirana.database.elastic_search.models import ChunkDocES

# --- Фикстуры ---


@pytest.fixture()
def base_doc_context_storage() -> ProcessedDocContext:
    """Контекст для тестов сохранения."""
    return ProcessedDocContext(
        source_id=uuid4(), processed_doc_id=uuid4(), filepath="/test.doc", language="ru"
    )


@pytest.fixture()
def sample_processed_fragments() -> list[TextFragment]:
    """Список обработанных фрагментов с векторами."""
    doc_id = uuid4()  # Общий для всех фрагментов в этом примере
    unit_id_1 = uuid4()
    unit_id_2 = uuid4()
    return [
        TextFragment(
            parent_unit_db_id=unit_id_1,
            processed_doc_id=doc_id,
            text="Текст первого чанка.",
            sequence_order_in_unit=0,
            chunking_method="recursive",
            token_count=5,
            vector=[0.1] * 10,
            vector_model_name="test_model/v1",  # 10 - размерность вектора
        ),
        TextFragment(
            parent_unit_db_id=unit_id_1,
            processed_doc_id=doc_id,
            text="Второй чанк из первого юнита.",
            sequence_order_in_unit=1,
            chunking_method="recursive",
            token_count=7,
            vector=[0.2] * 10,
            vector_model_name="test_model/v1",
        ),
        TextFragment(
            parent_unit_db_id=unit_id_2,
            processed_doc_id=doc_id,
            text="Третий чанк.",
            sequence_order_in_unit=0,
            chunking_method="recursive",
            token_count=6,
            vector=[0.3] * 10,
            vector_model_name="test_model/v1",
        ),
    ]


# Моки для репозиториев и клиентов
@pytest.fixture()
def mock_chunk_pg_repo() -> MagicMock:
    repo_mock = MagicMock(spec=ChunkRepository)

    # Мок для bulk_create должен возвращать список db_schemas.ChunkRead
    # и присваивать chunk_id
    async def fake_bulk_create_pg_chunks(chunks_in: list[db_schemas.ChunkCreate]):
        created_dtos = []
        for _i, chunk_dto_in in enumerate(chunks_in):
            # Присваиваем ID и возвращаем DTO чтения
            # ВАЖНО: Мок должен попытаться сохранить порядок или предоставить
            # механизм для сопоставления, если тест это проверяет.
            # Сейчас мы просто создаем новые UUID.
            new_id = uuid4()
            created_dtos.append(
                db_schemas.ChunkRead(
                    chunk_id=new_id,  # Это будет использоваться для ES и Qdrant ID
                    unit_id=chunk_dto_in.unit_id,
                    processed_doc_id=chunk_dto_in.processed_doc_id,
                    sequence_order_in_unit=chunk_dto_in.sequence_order_in_unit,
                    chunking_method=chunk_dto_in.chunking_method,
                    token_count=chunk_dto_in.token_count,
                )
            )
        return created_dtos

    repo_mock.bulk_create = AsyncMock(side_effect=fake_bulk_create_pg_chunks)
    return repo_mock


@pytest.fixture()
def mock_es_client() -> MagicMock:
    client_mock = MagicMock(spec=ElasticsearchClient)
    client_mock.bulk_index_chunks = AsyncMock(return_value=True)  # По умолчанию успешно
    client_mock.index_summary = AsyncMock(return_value=True)  # Для резюме чанков
    client_mock.bulk_index_entities = AsyncMock(return_value=True)  # Для NER в ES
    return client_mock


@pytest.fixture()
def mock_vector_db_client() -> MagicMock:
    client_mock = MagicMock(spec=VectorDBClient)
    client_mock.collection_exists = AsyncMock(return_value=True)  # Коллекция уже есть
    client_mock.upsert_points = AsyncMock(return_value=True)  # По умолчанию успешно
    return client_mock


QDRANT_TEST_COLLECTION_NAME = "test_kirana_chunks_v1"

# --- Тесты ---


@pytest.mark.asyncio()
async def test_save_processed_data_success_only_chunks(
    base_doc_context_storage: ProcessedDocContext,
    sample_processed_fragments: list[TextFragment],  # Получаем "шаблонные" фрагменты
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Тест успешного сохранения данных чанков во все хранилища."""

    # Копируем фрагменты и СРАЗУ УСТАНАВЛИВАЕМ processed_doc_id из контекста
    fragments_to_save = []
    for frag_template in sample_processed_fragments:
        copied_frag = copy.deepcopy(frag_template)
        # ВАЖНО: Устанавливаем processed_doc_id из текущего контекста теста!
        copied_frag.processed_doc_id = base_doc_context_storage.processed_doc_id
        fragments_to_save.append(copied_frag)

    await save_processed_data(
        context=base_doc_context_storage,
        processed_fragments=fragments_to_save,
        chunk_pg_repo=mock_chunk_pg_repo,
        es_client=mock_es_client,
        vector_db_client=mock_vector_db_client,
        qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
        process_only_chunks=True,
    )

    # 1. Проверка вызова PostgreSQL ChunkRepository.bulk_create
    mock_chunk_pg_repo.bulk_create.assert_called_once()
    pg_chunks_call_args: list[db_schemas.ChunkCreate] = mock_chunk_pg_repo.bulk_create.call_args[1][
        "chunks_in"
    ]
    assert len(pg_chunks_call_args) == len(fragments_to_save)

    for i, frag_in_call in enumerate(pg_chunks_call_args):
        assert frag_in_call.unit_id == fragments_to_save[i].parent_unit_db_id
        # ТЕПЕРЬ ЭТОТ ASSERT ДОЛЖЕН ПРОЙТИ:
        assert frag_in_call.processed_doc_id == fragments_to_save[i].processed_doc_id
        # (так как мы его только что синхронизировали с base_doc_context_storage.processed_doc_id)
        assert frag_in_call.processed_doc_id == base_doc_context_storage.processed_doc_id

    for frag in fragments_to_save:
        assert isinstance(frag.chunk_db_id, UUID)

    # 2. Проверка вызова ElasticsearchClient.bulk_index_chunks
    mock_es_client.bulk_index_chunks.assert_called_once()
    es_docs_call_args: list[ChunkDocES] = mock_es_client.bulk_index_chunks.call_args[1][
        "chunk_docs"
    ]
    assert len(es_docs_call_args) == len(fragments_to_save)
    for i, es_doc in enumerate(es_docs_call_args):
        assert es_doc.chunk_id == fragments_to_save[i].chunk_db_id
        assert es_doc.text_content_original == fragments_to_save[i].text
        assert es_doc.source_id == base_doc_context_storage.source_id
        assert es_doc.processed_doc_id == base_doc_context_storage.processed_doc_id
        assert hasattr(es_doc, "entity_ids")
        assert isinstance(es_doc.entity_ids, list)

    # 3. Проверка вызова VectorDBClient.upsert_points
    mock_vector_db_client.upsert_points.assert_called_once()
    qdrant_points_call_args: list[VectorPoint] = mock_vector_db_client.upsert_points.call_args[1][
        "points"
    ]
    assert len(qdrant_points_call_args) == len(fragments_to_save)

    for q_point in qdrant_points_call_args:
        # Находим исходный фрагмент по ID
        original_frag = next(f for f in fragments_to_save if f.chunk_db_id == q_point.id)
        assert q_point.vector == original_frag.vector
        assert isinstance(q_point.payload, ChunkPayload)
        assert q_point.payload.chunk_id == original_frag.chunk_db_id
        assert q_point.payload.source_id == base_doc_context_storage.source_id
        assert q_point.payload.model_name == original_frag.vector_model_name
        assert hasattr(q_point.payload, "entity_ids")
        assert isinstance(q_point.payload.entity_ids, list)

    passed_collection_name = mock_vector_db_client.upsert_points.call_args[1]["collection_name"]
    assert passed_collection_name == QDRANT_TEST_COLLECTION_NAME


@pytest.mark.asyncio()
async def test_save_no_fragments(
    base_doc_context_storage: ProcessedDocContext,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Тест: если нет фрагментов, клиенты БД не должны вызываться."""
    await save_processed_data(
        context=base_doc_context_storage,
        processed_fragments=[],  # Пустой список
        chunk_pg_repo=mock_chunk_pg_repo,
        es_client=mock_es_client,
        vector_db_client=mock_vector_db_client,
        qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
        process_only_chunks=True,
    )
    mock_chunk_pg_repo.bulk_create.assert_not_called()
    mock_es_client.bulk_index_chunks.assert_not_called()
    mock_vector_db_client.upsert_points.assert_not_called()


@pytest.mark.asyncio()
async def test_save_pg_fails(
    base_doc_context_storage: ProcessedDocContext,
    sample_processed_fragments: list[TextFragment],
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Тест: ошибка StorageError, если сохранение в PG падает."""
    mock_chunk_pg_repo.bulk_create.side_effect = DatabaseError("PG Bulk Create Failed")
    with pytest.raises(StorageError, match="Failed to save chunk metadata to PostgreSQL"):
        await save_processed_data(
            context=base_doc_context_storage,
            processed_fragments=sample_processed_fragments,
            chunk_pg_repo=mock_chunk_pg_repo,
            es_client=mock_es_client,
            vector_db_client=mock_vector_db_client,
            qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
            process_only_chunks=True,
        )
    mock_es_client.bulk_index_chunks.assert_not_called()  # Не должны дойти до ES
    mock_vector_db_client.upsert_points.assert_not_called()  # И до Qdrant


@pytest.mark.asyncio()
async def test_save_es_fails(
    base_doc_context_storage: ProcessedDocContext,
    sample_processed_fragments: list[TextFragment],
    mock_chunk_pg_repo: MagicMock,  # Успешный мок
    mock_es_client: MagicMock,  # Мок, который упадет
    mock_vector_db_client: MagicMock,
) -> None:
    """Тест: при ошибке ES (DatabaseError) оборачивается в StorageError и пробрасывается."""
    mock_es_client.bulk_index_chunks.side_effect = DatabaseError("ES Bulk Index Failed")
    with pytest.raises(StorageError, match="ES Bulk Index Failed"):
        await save_processed_data(
            context=base_doc_context_storage,
            processed_fragments=sample_processed_fragments,
            chunk_pg_repo=mock_chunk_pg_repo,
            es_client=mock_es_client,
            vector_db_client=mock_vector_db_client,
            qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
            process_only_chunks=True,
        )
    mock_chunk_pg_repo.bulk_create.assert_called_once()  # PG должен был отработать
    mock_vector_db_client.upsert_points.assert_not_called()  # Не должны дойти до Qdrant


@pytest.mark.asyncio()
async def test_save_missing_vector_raises_before_es(
    base_doc_context_storage: ProcessedDocContext,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Чанк с chunk_db_id и parent без вектора — StorageError до ES/Qdrant."""
    doc_id = base_doc_context_storage.processed_doc_id
    assert doc_id is not None
    unit_id = uuid4()
    bad = TextFragment(
        parent_unit_db_id=unit_id,
        processed_doc_id=doc_id,
        text="Есть текст.",
        sequence_order_in_unit=0,
        chunking_method="recursive",
        token_count=3,
        vector=None,
        vector_model_name=None,
        chunk_db_id=uuid4(),
    )
    with pytest.raises(StorageError, match="без вектора"):
        await save_processed_data(
            context=base_doc_context_storage,
            processed_fragments=[bad],
            chunk_pg_repo=mock_chunk_pg_repo,
            es_client=mock_es_client,
            vector_db_client=mock_vector_db_client,
            qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
            process_only_chunks=True,
        )
    mock_chunk_pg_repo.bulk_create.assert_not_called()
    mock_es_client.bulk_index_chunks.assert_not_called()
    mock_vector_db_client.upsert_points.assert_not_called()


@pytest.mark.asyncio()
async def test_save_empty_chunk_text_raises_before_es(
    base_doc_context_storage: ProcessedDocContext,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Пустой текст чанка с chunk_db_id — StorageError до ES."""
    doc_id = base_doc_context_storage.processed_doc_id
    assert doc_id is not None
    unit_id = uuid4()
    bad = TextFragment(
        parent_unit_db_id=unit_id,
        processed_doc_id=doc_id,
        text="   ",
        sequence_order_in_unit=0,
        chunking_method="recursive",
        token_count=0,
        vector=[0.1] * 4,
        vector_model_name="m",
        chunk_db_id=uuid4(),
    )
    with pytest.raises(StorageError, match="пустым текстом"):
        await save_processed_data(
            context=base_doc_context_storage,
            processed_fragments=[bad],
            chunk_pg_repo=mock_chunk_pg_repo,
            es_client=mock_es_client,
            vector_db_client=mock_vector_db_client,
            qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
            process_only_chunks=True,
        )
    mock_es_client.bulk_index_chunks.assert_not_called()


@pytest.mark.asyncio()
async def test_save_qdrant_upsert_fails_raises_storage_error(
    base_doc_context_storage: ProcessedDocContext,
    sample_processed_fragments: list[TextFragment],
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Неуспешный upsert в Qdrant — StorageError после ES."""
    mock_vector_db_client.upsert_points = AsyncMock(return_value=False)
    fragments_to_save = []
    for frag_template in sample_processed_fragments:
        copied_frag = copy.deepcopy(frag_template)
        copied_frag.processed_doc_id = base_doc_context_storage.processed_doc_id
        fragments_to_save.append(copied_frag)

    with pytest.raises(StorageError, match="Qdrant"):
        await save_processed_data(
            context=base_doc_context_storage,
            processed_fragments=fragments_to_save,
            chunk_pg_repo=mock_chunk_pg_repo,
            es_client=mock_es_client,
            vector_db_client=mock_vector_db_client,
            qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
            process_only_chunks=True,
        )
    mock_es_client.bulk_index_chunks.assert_called_once()


@pytest.mark.asyncio()
async def test_save_no_processed_doc_id_in_context(
    sample_processed_fragments: list[TextFragment],
    # ... моки не нужны, т.к. упадет раньше
) -> None:
    """Тест: ошибка ProcessingError, если в контексте нет processed_doc_id."""
    context_no_id = ProcessedDocContext(source_id=uuid4(), filepath="t.txt", processed_doc_id=None)
    with pytest.raises(ProcessingError, match="processed_doc_id отсутствует в контексте"):
        await save_processed_data(
            context=context_no_id,
            processed_fragments=sample_processed_fragments,
            chunk_pg_repo=AsyncMock(),  # Передаем просто моки
            es_client=AsyncMock(),
            vector_db_client=AsyncMock(),
            qdrant_chunk_collection_name="test",
            process_only_chunks=True,
        )


# --- Тесты для сохранения NER сущностей ---


@pytest.fixture()
def mock_ner_repo() -> MagicMock:
    """Мок для NamedEntityMentionRepository."""
    from kirana.database.postgres.repositories import NamedEntityMentionRepository

    repo_mock = MagicMock(spec=NamedEntityMentionRepository)
    repo_mock.bulk_create = AsyncMock(return_value=[])
    repo_mock.list_by_document = AsyncMock(return_value=[])  # Для агрегации entity_ids
    return repo_mock


@pytest.mark.asyncio()
async def test_save_ner_entities_success(
    base_doc_context_storage: ProcessedDocContext,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
    mock_ner_repo: MagicMock,
) -> None:
    """Тест успешного сохранения NER сущностей."""
    from uuid import uuid4

    # Создаем фрагменты с NER сущностями
    chunk_id_1 = uuid4()
    chunk_id_2 = uuid4()

    fragments_with_ner = [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=base_doc_context_storage.processed_doc_id,
            text="Воланд появился в Москве.",
            sequence_order_in_unit=0,
            chunking_method="recursive",
            token_count=5,
            vector=[0.1] * 10,
            vector_model_name="test_model/v1",
            entities=[
                {
                    "entity_text": "Воланд",
                    "entity_type": "персонаж",
                    "start_offset_in_chunk": 0,
                    "end_offset_in_chunk": 6,
                    "ner_model_used": "urchade/gliner_large-v2.1",
                    "confidence_score": 0.95,
                },
                {
                    "entity_text": "Москве",
                    "entity_type": "место",
                    "start_offset_in_chunk": 20,
                    "end_offset_in_chunk": 26,
                    "ner_model_used": "urchade/gliner_large-v2.1",
                    "confidence_score": 0.88,
                },
            ],
        ),
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=base_doc_context_storage.processed_doc_id,
            text="Иван Бездомный встретил Берлиоза.",
            sequence_order_in_unit=1,
            chunking_method="recursive",
            token_count=6,
            vector=[0.2] * 10,
            vector_model_name="test_model/v1",
            entities=[
                {
                    "entity_text": "Иван Бездомный",
                    "entity_type": "персонаж",
                    "start_offset_in_chunk": 0,
                    "end_offset_in_chunk": 15,
                    "ner_model_used": "urchade/gliner_large-v2.1",
                    "confidence_score": 0.92,
                },
            ],
        ),
    ]

    # Мок для bulk_create должен возвращать chunk_db_id
    def fake_bulk_create(chunks_in):
        created_dtos = []
        for i, chunk_dto_in in enumerate(chunks_in):
            new_id = chunk_id_1 if i == 0 else chunk_id_2
            created_dtos.append(
                db_schemas.ChunkRead(
                    chunk_id=new_id,
                    unit_id=chunk_dto_in.unit_id,
                    processed_doc_id=chunk_dto_in.processed_doc_id,
                    sequence_order_in_unit=chunk_dto_in.sequence_order_in_unit,
                    chunking_method=chunk_dto_in.chunking_method,
                    token_count=chunk_dto_in.token_count,
                )
            )
        return created_dtos

    mock_chunk_pg_repo.bulk_create = AsyncMock(side_effect=fake_bulk_create)

    await save_processed_data(
        context=base_doc_context_storage,
        processed_fragments=fragments_with_ner,
        chunk_pg_repo=mock_chunk_pg_repo,
        es_client=mock_es_client,
        vector_db_client=mock_vector_db_client,
        qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
        ner_repo=mock_ner_repo,
        process_only_chunks=True,
    )

    # Проверяем, что chunk_db_id были установлены
    assert fragments_with_ner[0].chunk_db_id == chunk_id_1
    assert fragments_with_ner[1].chunk_db_id == chunk_id_2

    # Проверяем, что bulk_create для NER был вызван
    mock_ner_repo.bulk_create.assert_called_once()

    # Проверяем, что были переданы правильные сущности
    mentions_to_create = mock_ner_repo.bulk_create.call_args[1]["mentions_in"]
    assert len(mentions_to_create) == 3  # 2 + 1 сущности

    # Проверяем первую сущность
    assert mentions_to_create[0].chunk_id == chunk_id_1
    assert mentions_to_create[0].entity_text == "Воланд"
    assert mentions_to_create[0].entity_type == "персонаж"
    assert mentions_to_create[0].confidence_score == 0.95

    # Проверяем вторую сущность
    assert mentions_to_create[1].chunk_id == chunk_id_1
    assert mentions_to_create[1].entity_text == "Москве"
    assert mentions_to_create[1].entity_type == "место"

    # Проверяем третью сущность
    assert mentions_to_create[2].chunk_id == chunk_id_2
    assert mentions_to_create[2].entity_text == "Иван Бездомный"


@pytest.mark.asyncio()
async def test_save_ner_entities_no_ner_repo(
    base_doc_context_storage: ProcessedDocContext,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Тест что при отсутствии ner_repo сущности не сохраняются, но пайплайн не падает."""
    from uuid import uuid4

    chunk_id_1 = uuid4()

    fragments_with_ner = [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=base_doc_context_storage.processed_doc_id,
            text="Воланд появился.",
            sequence_order_in_unit=0,
            chunking_method="recursive",
            token_count=3,
            vector=[0.1] * 10,
            vector_model_name="test_model/v1",
            entities=[
                {
                    "entity_text": "Воланд",
                    "entity_type": "персонаж",
                    "start_offset_in_chunk": 0,
                    "end_offset_in_chunk": 6,
                    "ner_model_used": "urchade/gliner_large-v2.1",
                    "confidence_score": 0.95,
                },
            ],
        ),
    ]

    def fake_bulk_create(chunks_in):
        return [
            db_schemas.ChunkRead(
                chunk_id=chunk_id_1,
                unit_id=chunks_in[0].unit_id,
                processed_doc_id=chunks_in[0].processed_doc_id,
                sequence_order_in_unit=chunks_in[0].sequence_order_in_unit,
                chunking_method=chunks_in[0].chunking_method,
                token_count=chunks_in[0].token_count,
            )
        ]

    mock_chunk_pg_repo.bulk_create = AsyncMock(side_effect=fake_bulk_create)

    # Функция должна завершиться без ошибки, даже если ner_repo=None
    await save_processed_data(
        context=base_doc_context_storage,
        processed_fragments=fragments_with_ner,
        chunk_pg_repo=mock_chunk_pg_repo,
        es_client=mock_es_client,
        vector_db_client=mock_vector_db_client,
        qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
        ner_repo=None,  # ner_repo не передан
        process_only_chunks=True,
    )

    # Проверяем, что chunk_db_id был установлен
    assert fragments_with_ner[0].chunk_db_id == chunk_id_1


@pytest.mark.asyncio()
async def test_save_ner_entities_db_error(
    base_doc_context_storage: ProcessedDocContext,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
    mock_ner_repo: MagicMock,
) -> None:
    """Тест обработки ошибки при сохранении NER сущностей."""
    from uuid import uuid4

    chunk_id_1 = uuid4()

    fragments_with_ner = [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=base_doc_context_storage.processed_doc_id,
            text="Воланд появился.",
            sequence_order_in_unit=0,
            chunking_method="recursive",
            token_count=3,
            vector=[0.1] * 10,
            vector_model_name="test_model/v1",
            entities=[
                {
                    "entity_text": "Воланд",
                    "entity_type": "персонаж",
                    "start_offset_in_chunk": 0,
                    "end_offset_in_chunk": 6,
                    "ner_model_used": "urchade/gliner_large-v2.1",
                    "confidence_score": 0.95,
                },
            ],
        ),
    ]

    def fake_bulk_create(chunks_in):
        return [
            db_schemas.ChunkRead(
                chunk_id=chunk_id_1,
                unit_id=chunks_in[0].unit_id,
                processed_doc_id=chunks_in[0].processed_doc_id,
                sequence_order_in_unit=chunks_in[0].sequence_order_in_unit,
                chunking_method=chunks_in[0].chunking_method,
                token_count=chunks_in[0].token_count,
            )
        ]

    mock_chunk_pg_repo.bulk_create = AsyncMock(side_effect=fake_bulk_create)

    # Мок для ner_repo выбрасывает ошибку
    mock_ner_repo.bulk_create.side_effect = DatabaseError("NER save failed")

    with pytest.raises(StorageError, match="Failed to save NER mentions to PostgreSQL"):
        await save_processed_data(
            context=base_doc_context_storage,
            processed_fragments=fragments_with_ner,
            chunk_pg_repo=mock_chunk_pg_repo,
            es_client=mock_es_client,
            vector_db_client=mock_vector_db_client,
            qdrant_chunk_collection_name=QDRANT_TEST_COLLECTION_NAME,
            ner_repo=mock_ner_repo,
            process_only_chunks=True,
        )
