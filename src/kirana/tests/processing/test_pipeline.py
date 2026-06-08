# tests/processing/test_pipeline.py

from unittest.mock import (
    AsyncMock,
    MagicMock,
    patch,
)
from uuid import uuid4

import pytest
import tiktoken

# Импортируем DTO для моков репозиториев
from kirana.database import schemas as db_schemas
from kirana.database.elastic_search.client import ElasticsearchClient

# Импортируем типы репозиториев/клиентов для аннотаций моков
from kirana.database.postgres.repositories import (
    ChunkRepository,
    NamedEntityMentionRepository,
    ProcessedDocumentRepository,
    SourceDocumentRepository,
    StructuralUnitRepository,
)
from kirana.database.qdrant.client import VectorDBClient

# Импортируем модели, используемые как вход/выход шагов
from kirana.processing.common.models import (
    ExtractedMetadata,
    ProcessedDocContext,
    ProcessingStatus,
    StructuredUnitInternal,
    TextFragment,
    UnitSummaryRecord,
)

# Импортируем контейнер зависимостей и тестируемый пайплайн
from kirana.processing.container import PipelineDependencies
from kirana.processing.pipeline import (
    ProcessingPipelineConfig,
    run_processing_pipeline,
)

# --- Фикстуры для Моков Зависимостей Пайплайна ---


@pytest.fixture()
def mock_tokenizer() -> MagicMock:
    # Создаем простой мок для tiktoken.Encoding, если его методы вызываются где-то
    # Например, внутри get_chunker_instance или get_vectorizer_instance, если они создают новый токен.
    # В нашей текущей реализации pipeline мы передаем готовый tokenizer_instance, так что этот мок
    # может быть не строго необходим, если передавать реальный. Но для полного контроля лучше мок.
    tokenizer_instance_mock = MagicMock(spec=tiktoken.Encoding)
    tokenizer_instance_mock.encode.return_value = [1, 2, 3]  # Пример
    tokenizer_instance_mock.decode.return_value = "decoded text"
    return tokenizer_instance_mock


@pytest.fixture()
def mock_source_doc_repo() -> MagicMock:
    mock = MagicMock(spec=SourceDocumentRepository)
    # initialize_processing -> create
    mock.create = AsyncMock(
        return_value=db_schemas.SourceDocumentRead(
            source_id=uuid4(),
            filepath="/mock/path",
            processing_status="new",
            added_timestamp="2023-01-01T00:00:00Z",  # type: ignore
        )
    )
    # mark_as_* -> update_status
    mock.update_status = AsyncMock(
        return_value=db_schemas.SourceDocumentRead(
            source_id=uuid4(),
            filepath="/mock/path",
            processing_status="processing",
            added_timestamp="2023-01-01T00:00:00Z",  # type: ignore
        )
    )
    return mock


@pytest.fixture()
def mock_processed_doc_repo() -> MagicMock:
    mock = MagicMock(spec=ProcessedDocumentRepository)
    mock.create = AsyncMock(
        return_value=db_schemas.ProcessedDocumentRead(
            processed_doc_id=uuid4(),
            source_id=uuid4(),
            title="Mocked Title",
            authors=[],
        )
    )
    return mock


@pytest.fixture()
def mock_structural_unit_repo() -> MagicMock:
    mock = MagicMock(spec=StructuralUnitRepository)

    # bulk_create должен вернуть List[db_schemas.StructuralUnitRead]
    # Предположим, он просто возвращает столько же объектов, сколько пришло, с присвоенными ID
    async def fake_su_bulk_create(units_in: list[db_schemas.StructuralUnitCreate]):
        return [
            db_schemas.StructuralUnitRead(
                unit_id=uuid4(),
                processed_doc_id=u.processed_doc_id,
                parent_unit_id=u.parent_unit_id,
                unit_type=u.unit_type,
                sequence_order=u.sequence_order,
                title=u.title,
            )
            for u in units_in
        ]

    mock.bulk_create = AsyncMock(side_effect=fake_su_bulk_create)
    return mock


@pytest.fixture()
def mock_chunk_pg_repo() -> MagicMock:
    mock = MagicMock(spec=ChunkRepository)

    async def fake_chunk_bulk_create(chunks_in: list[db_schemas.ChunkCreate]):
        return [
            db_schemas.ChunkRead(
                chunk_id=uuid4(),  # Новый ID для каждого созданного
                unit_id=c.unit_id,
                processed_doc_id=c.processed_doc_id,
                sequence_order_in_unit=c.sequence_order_in_unit,
                chunking_method=c.chunking_method,
            )
            for c in chunks_in
        ]

    mock.bulk_create = AsyncMock(side_effect=fake_chunk_bulk_create)
    return mock


@pytest.fixture()
def mock_es_client() -> MagicMock:
    mock = MagicMock(spec=ElasticsearchClient)
    mock.bulk_index_chunks = AsyncMock(return_value=True)
    # Добавим другие методы, если они будут вызываться, например, для юнитов
    return mock


@pytest.fixture()
def mock_vector_db_client() -> MagicMock:
    mock = MagicMock(spec=VectorDBClient)
    mock.upsert_points = AsyncMock(return_value=True)
    return mock


# --- Фикстура для конфигурации пайплайна ---
@pytest.fixture()
def default_pipeline_config() -> ProcessingPipelineConfig:
    return ProcessingPipelineConfig(
        qdrant_chunk_collection_name="test_chunks_pipeline",
        chunk_size=100,  # Меньше для тестов
        chunk_overlap=10,
        process_only_chunks=True,  # Фокусируемся на чанках
    )


@pytest.fixture()
def pipeline_dependencies(
    mock_source_doc_repo: MagicMock,
    mock_processed_doc_repo: MagicMock,
    mock_structural_unit_repo: MagicMock,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> PipelineDependencies:
    """Собирает контейнер зависимостей из моков для тестов пайплайна."""
    return PipelineDependencies(
        source_doc_repo=mock_source_doc_repo,
        processed_doc_repo=mock_processed_doc_repo,
        structural_unit_repo=mock_structural_unit_repo,
        chunk_pg_repo=mock_chunk_pg_repo,
        es_client=mock_es_client,
        vector_db_client=mock_vector_db_client,
    )


# --- Основной Тест Пайплайна (Счастливый Путь) ---


@pytest.mark.asyncio()
@patch("kirana.processing.steps.initialization_step.initialize_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_completed")
@patch("kirana.processing.steps.initialization_step.mark_as_failed")
@patch("kirana.processing.steps.preprocessing_step.preprocess_file")
@patch("kirana.processing.steps.parsing_step.parse_document_structure")
@patch("kirana.processing.steps.db_logging_step.save_processed_document")
@patch("kirana.processing.steps.db_logging_step.save_structural_units")
@patch("kirana.processing.steps.chunking_step.chunk_document_units")
@patch("kirana.processing.steps.vectorization_step.vectorize_data")
@patch("kirana.processing.steps.ner_step.extract_entities_from_chunks")
@patch("kirana.processing.steps.enrichment_step.generate_chunk_summaries")
@patch("kirana.processing.steps.coreference_step.resolve_coreferences")
@patch("kirana.processing.steps.storage_step.save_processed_data")
async def test_run_processing_pipeline_happy_path_chunks_only(
    mock_save_data: AsyncMock,
    mock_coreference: AsyncMock,
    mock_enrichment: AsyncMock,
    mock_ner: AsyncMock,
    mock_vectorize_data: AsyncMock,
    mock_chunk_units: AsyncMock,
    mock_save_su: AsyncMock,  # save_structural_units
    mock_save_pd: AsyncMock,  # save_processed_document
    mock_parse_doc: AsyncMock,
    mock_preprocess: AsyncMock,
    mock_mark_failed: AsyncMock,  # Не должен вызваться
    mock_mark_completed: AsyncMock,
    mock_mark_processing: AsyncMock,
    mock_init_proc: AsyncMock,  # initialize_processing
    # Наши фикстуры для репозиториев и клиентов
    default_pipeline_config: ProcessingPipelineConfig,
    pipeline_dependencies: PipelineDependencies,
    mock_tokenizer: MagicMock,
    mock_source_doc_repo: MagicMock,
) -> None:
    """Тестирует успешный сквозной проход пайплайна (только чанки)."""
    test_filepath = "/test/dummy.fb2"
    generated_source_id = uuid4()
    generated_processed_doc_id = uuid4()  # Мок save_processed_document вернет это

    # Настраиваем возвращаемые значения для моков шагов
    mock_init_proc.return_value = (generated_source_id, test_filepath)

    # preprocess_file модифицирует context, устанавливает extracted_metadata
    def preprocess_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            # Устанавливаем extracted_metadata как в реальном коде
            context.extracted_metadata = ExtractedMetadata(
                title="Test Document",
                authors=["Test Author"],
                language="ru",
                raw={"filepath": test_filepath, "detected_format": "fb2"},
            )
            context.detected_format = "fb2"

    mock_preprocess.side_effect = preprocess_side_effect
    # parse_document_structure возвращает List[StructuredUnitInternal]
    mock_parsed_units = [
        StructuredUnitInternal(
            db_id=uuid4(),
            unit_type="section",
            sequence_order=0,
            title="Глава 1",
            text_content="Текст главы 1",
            level=1,
            parsing_method="test",
        ),
        StructuredUnitInternal(
            db_id=uuid4(),
            unit_type="section",
            sequence_order=1,
            title="Глава 2",
            text_content="Текст главы 2",
            level=1,
            parsing_method="test",
        ),
    ]
    mock_parse_doc.return_value = mock_parsed_units
    # save_processed_document возвращает processed_doc_id
    mock_save_pd.return_value = generated_processed_doc_id
    # save_structural_units возвращает map или модифицирует units (сейчас ничего не проверяем от него, только вызов)
    mock_save_su.return_value = (
        None  # Не возвращает полезных данных для пайплайна (модифицирует units)
    )
    # chunk_document_units возвращает List[TextFragment]
    mock_fragments = [
        TextFragment(
            parent_unit_db_id=mock_parsed_units[0].db_id,
            processed_doc_id=generated_processed_doc_id,
            text="Чанк 1.1",
            sequence_order_in_unit=0,
        ),
        TextFragment(
            parent_unit_db_id=mock_parsed_units[0].db_id,
            processed_doc_id=generated_processed_doc_id,
            text="Чанк 1.2",
            sequence_order_in_unit=1,
        ),
        TextFragment(
            parent_unit_db_id=mock_parsed_units[1].db_id,
            processed_doc_id=generated_processed_doc_id,
            text="Чанк 2.1",
            sequence_order_in_unit=0,
        ),
    ]
    mock_chunk_units.return_value = mock_fragments
    mock_ner.return_value = None
    mock_vectorize_data.return_value = None
    mock_save_data.return_value = None
    mock_mark_processing.return_value = None
    mock_mark_completed.return_value = None
    mock_coreference.return_value = None
    mock_enrichment.return_value = None

    mock_llm = MagicMock()
    source_id_out, final_status_out = await run_processing_pipeline(
        filepath=test_filepath,
        pipeline_config=default_pipeline_config,
        dependencies=pipeline_dependencies,
        tokenizer_instance=mock_tokenizer,
        llm=mock_llm,
    )

    assert source_id_out == generated_source_id
    assert final_status_out == ProcessingStatus.COMPLETED

    # Проверяем, что все шаги были вызваны
    mock_init_proc.assert_called_once_with(
        filepath=test_filepath, source_doc_repo=mock_source_doc_repo
    )
    mock_mark_processing.assert_called_once_with(
        source_id=generated_source_id, source_doc_repo=mock_source_doc_repo
    )
    mock_preprocess.assert_called_once()  # Проверяем, что был вызван
    # Проверяем аргументы у mock_preprocess (context)
    preprocess_context_arg: ProcessedDocContext = mock_preprocess.call_args[1]["context"]
    assert preprocess_context_arg.source_id == generated_source_id
    assert preprocess_context_arg.filepath == test_filepath

    mock_parse_doc.assert_called_once()
    parse_doc_context_arg: ProcessedDocContext = mock_parse_doc.call_args[1]["context"]
    assert parse_doc_context_arg.source_id == generated_source_id  # Контекст должен был передаться

    mock_save_pd.assert_called_once()
    # Контекст в save_pd должен быть тем же самым объектом, что был в preprocess и parse
    save_pd_context_arg: ProcessedDocContext = mock_save_pd.call_args[1]["context"]
    assert save_pd_context_arg is parse_doc_context_arg  # Проверка передачи объекта контекста

    mock_save_su.assert_called_once()
    # Проверяем, что юниты из parse_doc были переданы в save_su
    assert mock_save_su.call_args[1]["units"] == mock_parsed_units
    # И контекст тоже
    save_su_context_arg: ProcessedDocContext = mock_save_su.call_args[1]["context"]
    assert (
        save_su_context_arg is parse_doc_context_arg
    )  # Контекст должен обновиться processed_doc_id

    mock_chunk_units.assert_called_once()
    assert mock_chunk_units.call_args[1]["all_units"] == mock_parsed_units
    assert mock_chunk_units.call_args[1]["tokenizer_instance"] == mock_tokenizer
    chunk_units_context_arg: ProcessedDocContext = mock_chunk_units.call_args[1]["context"]
    assert chunk_units_context_arg is parse_doc_context_arg  # Контекст обновлен

    mock_vectorize_data.assert_called_once()
    assert mock_vectorize_data.call_args[1]["fragments"] == mock_fragments
    assert mock_vectorize_data.call_args[1]["process_only_chunks"] is True
    # Юниты не должны передаваться при process_only_chunks=True
    assert mock_vectorize_data.call_args[1]["units_to_vectorize"] is None

    mock_save_data.assert_called_once()
    assert mock_save_data.call_args[1]["processed_fragments"] == mock_fragments
    assert mock_save_data.call_args[1]["process_only_chunks"] is True
    # Проверка репозиториев/клиентов, переданных в save_data
    assert mock_save_data.call_args[1]["chunk_pg_repo"] == pipeline_dependencies.chunk_pg_repo
    assert mock_save_data.call_args[1]["es_client"] == pipeline_dependencies.es_client
    assert mock_save_data.call_args[1]["vector_db_client"] == pipeline_dependencies.vector_db_client
    assert (
        mock_save_data.call_args[1]["qdrant_chunk_collection_name"]
        == default_pipeline_config.qdrant_chunk_collection_name
    )

    mock_mark_completed.assert_called_once_with(
        source_id=generated_source_id, source_doc_repo=mock_source_doc_repo
    )
    mock_mark_failed.assert_not_called()  # Не должен вызываться при успехе


@pytest.mark.asyncio()
@patch("kirana.processing.steps.initialization_step.initialize_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_completed")
@patch("kirana.processing.steps.initialization_step.mark_as_failed")
@patch("kirana.processing.steps.preprocessing_step.preprocess_file")
@patch("kirana.processing.steps.parsing_step.parse_document_structure")
@patch("kirana.processing.steps.db_logging_step.save_processed_document")
@patch("kirana.processing.steps.db_logging_step.save_structural_units")
@patch("kirana.processing.steps.chunking_step.chunk_document_units")
@patch("kirana.processing.steps.vectorization_step.vectorize_data")
@patch("kirana.processing.steps.raptor_step.generate_raptor_summaries")
@patch("kirana.processing.steps.storage_step.save_processed_data")
async def test_run_processing_pipeline_partial_tree_only(
    mock_save_data: AsyncMock,
    mock_raptor: AsyncMock,
    mock_vectorize_data: AsyncMock,
    mock_chunk_units: AsyncMock,
    mock_save_su: AsyncMock,
    mock_save_pd: AsyncMock,
    mock_parse_doc: AsyncMock,
    mock_preprocess: AsyncMock,
    mock_mark_failed: AsyncMock,
    mock_mark_completed: AsyncMock,
    mock_mark_processing: AsyncMock,
    mock_init_proc: AsyncMock,
    default_pipeline_config: ProcessingPipelineConfig,
    pipeline_dependencies: PipelineDependencies,
    mock_tokenizer: MagicMock,
    mock_source_doc_repo: MagicMock,
) -> None:
    """При отсутствии чанков (пустой/битый документ) пайплайн обрывается с FAILED; RAPTOR и save не вызываются."""
    test_filepath = "/test/empty_chunks.fb2"
    generated_source_id = uuid4()
    generated_processed_doc_id = uuid4()

    mock_init_proc.return_value = (generated_source_id, test_filepath)

    def preprocess_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            context.extracted_metadata = ExtractedMetadata(
                title="Test",
                authors=[],
                language="ru",
                raw={"filepath": test_filepath, "detected_format": "fb2"},
            )
            context.detected_format = "fb2"

    mock_preprocess.side_effect = preprocess_side_effect
    mock_parsed_units = [
        StructuredUnitInternal(
            db_id=uuid4(),
            unit_type="chapter",
            sequence_order=0,
            title="Chapter 1",
            text_content="",
            level=1,
            parsing_method="test",
        ),
    ]
    mock_parse_doc.return_value = mock_parsed_units

    def save_pd_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            context.processed_doc_id = generated_processed_doc_id
        return generated_processed_doc_id

    mock_save_pd.side_effect = save_pd_side_effect
    mock_save_su.return_value = None
    mock_chunk_units.return_value = []  # Нет чанков
    mock_mark_processing.return_value = None
    mock_mark_failed.return_value = None

    pipeline_config = ProcessingPipelineConfig(
        qdrant_chunk_collection_name="test_chunks",
        chunk_size=100,
        chunk_overlap=10,
        process_only_chunks=False,
    )

    source_id_out, final_status_out = await run_processing_pipeline(
        filepath=test_filepath,
        pipeline_config=pipeline_config,
        dependencies=pipeline_dependencies,
        tokenizer_instance=mock_tokenizer,
        llm=None,
    )

    assert source_id_out == generated_source_id
    assert final_status_out == ProcessingStatus.FAILED
    mock_mark_failed.assert_called_once()
    mock_mark_failed.assert_called_with(
        source_id=generated_source_id,
        source_doc_repo=mock_source_doc_repo,
        error_message="No text chunks: document is empty or invalid.",
    )
    mock_vectorize_data.assert_not_called()
    mock_raptor.assert_not_called()
    mock_save_data.assert_not_called()
    mock_mark_completed.assert_not_called()


@pytest.mark.asyncio()
@patch("kirana.processing.steps.initialization_step.initialize_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_completed")
@patch("kirana.processing.steps.initialization_step.mark_as_failed")
@patch("kirana.processing.steps.preprocessing_step.preprocess_file")
@patch("kirana.processing.steps.parsing_step.parse_document_structure")
@patch("kirana.processing.steps.db_logging_step.save_processed_document")
@patch("kirana.processing.steps.db_logging_step.save_structural_units")
@patch("kirana.processing.steps.chunking_step.chunk_document_units")
@patch("kirana.processing.steps.vectorization_step.vectorize_data")
@patch("kirana.processing.steps.ner_step.extract_entities_from_chunks")
@patch("kirana.processing.steps.enrichment_step.generate_chunk_summaries")
@patch("kirana.processing.steps.unit_vectorization_and_storage_step.save_unit_vectors_to_qdrant")
@patch("kirana.processing.steps.raptor_step.generate_raptor_summaries")
@patch("kirana.processing.steps.storage_step.save_processed_data")
async def test_run_processing_pipeline_with_enrichment_and_raptor(
    mock_save_data: AsyncMock,
    mock_raptor: AsyncMock,
    mock_save_unit_vectors: AsyncMock,
    mock_enrichment: AsyncMock,
    mock_ner: AsyncMock,
    mock_vectorize_data: AsyncMock,
    mock_chunk_units: AsyncMock,
    mock_save_su: AsyncMock,
    mock_save_pd: AsyncMock,
    mock_parse_doc: AsyncMock,
    mock_preprocess: AsyncMock,
    mock_mark_failed: AsyncMock,
    mock_mark_completed: AsyncMock,
    mock_mark_processing: AsyncMock,
    mock_init_proc: AsyncMock,
    default_pipeline_config: ProcessingPipelineConfig,
    pipeline_dependencies: PipelineDependencies,
    mock_tokenizer: MagicMock,
    mock_source_doc_repo: MagicMock,
) -> None:
    """Тестирует полный пайплайн с обогащением (суммаризация) и RAPTOR."""
    from unittest.mock import MagicMock

    from langchain_core.language_models import BaseLanguageModel as LLM
    from langchain_core.messages import AIMessage

    test_filepath = "/test/dummy.fb2"
    generated_source_id = uuid4()
    generated_processed_doc_id = uuid4()

    # Настраиваем конфигурацию для полной обработки (не только чанки)
    pipeline_config = ProcessingPipelineConfig(
        qdrant_chunk_collection_name="test_chunks",
        chunk_size=100,
        chunk_overlap=10,
        process_only_chunks=False,  # Включаем обработку юнитов
    )

    # Создаем мок LLM, который возвращает AIMessage с content (как ChatOpenAI)
    mock_llm = MagicMock(spec=LLM)
    mock_llm.model_name = "test-model"
    mock_llm.model = "test-model"

    # Мок для ainvoke, который возвращает AIMessage с content
    async def mock_ainvoke(messages):
        # Если передан список сообщений (как в ChatOpenAI)
        if isinstance(messages, list):
            return AIMessage(content="Generated summary")
        # Иначе возвращаем строку (для обратной совместимости)
        return "Generated summary"

    mock_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)

    # Настраиваем возвращаемые значения
    mock_init_proc.return_value = (generated_source_id, test_filepath)

    # preprocess_file модифицирует context, устанавливает extracted_metadata
    def preprocess_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            # Устанавливаем extracted_metadata как в реальном коде
            context.extracted_metadata = ExtractedMetadata(
                title="Test Document",
                authors=["Test Author"],
                language="ru",
                raw={"filepath": test_filepath, "detected_format": "fb2"},
            )
            context.detected_format = "fb2"

    mock_preprocess.side_effect = preprocess_side_effect

    mock_parsed_units = [
        StructuredUnitInternal(
            db_id=uuid4(),
            unit_type="chapter",
            sequence_order=0,
            title="Chapter 1",
            text_content="Chapter 1 text",
            level=1,
            parsing_method="test",
        ),
    ]
    mock_parse_doc.return_value = mock_parsed_units

    # save_processed_document устанавливает processed_doc_id в контексте
    def save_pd_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            context.processed_doc_id = generated_processed_doc_id
        return generated_processed_doc_id

    mock_save_pd.side_effect = save_pd_side_effect
    mock_save_su.return_value = None

    mock_fragments = [
        TextFragment(
            parent_unit_db_id=mock_parsed_units[0].db_id,
            processed_doc_id=generated_processed_doc_id,
            text="Chunk 1 text",
            sequence_order_in_unit=0,
        ),
    ]
    mock_chunk_units.return_value = mock_fragments
    mock_ner.return_value = None
    mock_vectorize_data.return_value = None
    mock_enrichment.return_value = None
    unit_summary_records = [
        UnitSummaryRecord(
            unit_id=mock_parsed_units[0].db_id,
            text="Unit summary",
            hierarchy_level=1,
            child_chunk_ids=None,
        )
    ]
    mock_raptor.return_value = unit_summary_records
    mock_save_unit_vectors.return_value = None
    mock_save_data.return_value = None
    mock_mark_processing.return_value = None
    mock_mark_completed.return_value = None

    source_id_out, final_status_out = await run_processing_pipeline(
        filepath=test_filepath,
        pipeline_config=pipeline_config,
        dependencies=pipeline_dependencies,
        tokenizer_instance=mock_tokenizer,
        llm=mock_llm,
    )

    assert source_id_out == generated_source_id
    assert final_status_out == ProcessingStatus.COMPLETED

    # Векторизация только чанков (юниты — на шаге 8.5)
    mock_vectorize_data.assert_called_once()
    assert mock_vectorize_data.call_args[1]["units_to_vectorize"] is None
    assert mock_vectorize_data.call_args[1]["process_only_chunks"] is True

    # Проверяем, что enrichment был вызван
    mock_enrichment.assert_called_once()
    assert mock_enrichment.call_args[1]["fragments"] == mock_fragments
    assert mock_enrichment.call_args[1]["llm"] == mock_llm

    # Проверяем, что RAPTOR был вызван
    mock_raptor.assert_called_once()
    assert mock_raptor.call_args[1]["processed_doc_id"] == generated_processed_doc_id
    assert mock_raptor.call_args[1]["llm"] == mock_llm

    # Шаг 8.5: векторы юнитов в Qdrant
    mock_save_unit_vectors.assert_called_once()
    assert mock_save_unit_vectors.call_args[1]["unit_summaries"] == unit_summary_records
    assert mock_save_unit_vectors.call_args[1]["document_id"] == generated_processed_doc_id
    assert mock_save_unit_vectors.call_args[1]["source_id"] == generated_source_id
    assert mock_save_unit_vectors.call_args[1]["collection_name"] == "test_chunks"
    assert mock_save_unit_vectors.call_args[1]["vector_db_client"] == pipeline_dependencies.vector_db_client

    # Проверяем, что резюме были добавлены в фрагменты
    # (enrichment должен был модифицировать fragments)
    # В реальном сценарии enrichment модифицирует fragments, добавляя summary
    # Здесь мы проверяем, что enrichment был вызван с правильными аргументами


# --- Тесты для NER интеграции ---


@pytest.mark.asyncio()
@patch("kirana.processing.pipeline.enrichment_step.generate_chunk_summaries")
@patch("kirana.processing.pipeline.coreference_step.resolve_coreferences")
@patch("kirana.processing.steps.initialization_step.initialize_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_completed")
@patch("kirana.processing.steps.initialization_step.mark_as_failed")
@patch("kirana.processing.steps.preprocessing_step.preprocess_file")
@patch("kirana.processing.steps.parsing_step.parse_document_structure")
@patch("kirana.processing.steps.db_logging_step.save_processed_document")
@patch("kirana.processing.steps.db_logging_step.save_structural_units")
@patch("kirana.processing.steps.chunking_step.chunk_document_units")
@patch("kirana.processing.steps.vectorization_step.vectorize_data")
@patch("kirana.processing.steps.ner_step.extract_entities_from_chunks")
@patch("kirana.processing.steps.storage_step.save_processed_data")
async def test_run_processing_pipeline_with_ner(
    mock_save_data: AsyncMock,
    mock_extract_entities: AsyncMock,
    mock_vectorize_data: AsyncMock,
    mock_chunk_units: AsyncMock,
    mock_save_su: AsyncMock,
    mock_save_pd: AsyncMock,
    mock_parse_doc: AsyncMock,
    mock_preprocess: AsyncMock,
    mock_mark_failed: AsyncMock,
    mock_mark_completed: AsyncMock,
    mock_mark_processing: AsyncMock,
    mock_init_proc: AsyncMock,
    mock_resolve_coref: AsyncMock,
    mock_gen_summaries: AsyncMock,
    pipeline_dependencies: PipelineDependencies,
    mock_tokenizer: MagicMock,
    mock_source_doc_repo: MagicMock,
    mock_processed_doc_repo: MagicMock,
    mock_structural_unit_repo: MagicMock,
    mock_chunk_pg_repo: MagicMock,
    mock_es_client: MagicMock,
    mock_vector_db_client: MagicMock,
) -> None:
    """Тест пайплайна с включенным NER."""

    test_filepath = "/test/dummy.fb2"
    generated_source_id = uuid4()
    generated_processed_doc_id = uuid4()

    mock_ner_repo = MagicMock(spec=NamedEntityMentionRepository)
    deps_with_ner = PipelineDependencies(
        source_doc_repo=mock_source_doc_repo,
        processed_doc_repo=mock_processed_doc_repo,
        structural_unit_repo=mock_structural_unit_repo,
        chunk_pg_repo=mock_chunk_pg_repo,
        es_client=mock_es_client,
        vector_db_client=mock_vector_db_client,
        ner_repo=mock_ner_repo,
    )

    # Настройка моков
    mock_init_proc.return_value = (generated_source_id, test_filepath)
    mock_mark_processing.return_value = None
    mock_mark_completed.return_value = None

    def preprocess_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            context.extracted_metadata = ExtractedMetadata(
                title="Test Document",
                language="ru",
            )
            context.detected_format = "fb2"

    mock_preprocess.side_effect = preprocess_side_effect

    mock_parsed_units = [
        StructuredUnitInternal(
            db_id=uuid4(),
            unit_type="chapter",
            sequence_order=0,
            title="Chapter 1",
            text_content="Chapter 1 text with Воланд and дьявол",
            level=1,
            parsing_method="test",
        ),
    ]
    mock_parse_doc.return_value = mock_parsed_units

    def save_pd_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            context.processed_doc_id = generated_processed_doc_id
        return generated_processed_doc_id

    mock_save_pd.side_effect = save_pd_side_effect
    mock_save_su.return_value = None

    mock_fragments = [
        TextFragment(
            parent_unit_db_id=mock_parsed_units[0].db_id,
            processed_doc_id=generated_processed_doc_id,
            text="Воланд появился в Москве. Это был дьявол.",
            sequence_order_in_unit=0,
        ),
    ]
    mock_chunk_units.return_value = mock_fragments
    mock_vectorize_data.return_value = None

    # Мок для NER - добавляет сущности в фрагменты
    def ner_side_effect(*args, **kwargs):
        fragments = kwargs.get("fragments", [])
        for fragment in fragments:
            fragment.entities = [
                {
                    "entity_text": "Воланд",
                    "entity_type": "персонаж",
                    "start_offset_in_chunk": 0,
                    "end_offset_in_chunk": 6,
                    "ner_model_used": "urchade/gliner_large-v2.1",
                    "confidence_score": 0.95,
                },
                {
                    "entity_text": "дьявол",
                    "entity_type": "сверхъестественное существо",
                    "start_offset_in_chunk": 30,
                    "end_offset_in_chunk": 36,
                    "ner_model_used": "urchade/gliner_large-v2.1",
                    "confidence_score": 0.88,
                },
            ]

    mock_extract_entities.side_effect = ner_side_effect

    mock_save_data.return_value = None
    mock_resolve_coref.return_value = None
    mock_gen_summaries.return_value = None

    mock_llm = MagicMock()
    mock_llm.model_name = "test-model"

    # Конфигурация пайплайна (NER всегда выполняется при наличии чанков)
    pipeline_config = ProcessingPipelineConfig(
        qdrant_chunk_collection_name="test_chunks",
        process_only_chunks=True,
    )

    source_id_out, final_status_out = await run_processing_pipeline(
        filepath=test_filepath,
        pipeline_config=pipeline_config,
        dependencies=deps_with_ner,
        tokenizer_instance=mock_tokenizer,
        llm=mock_llm,
    )

    assert source_id_out == generated_source_id
    assert final_status_out == ProcessingStatus.COMPLETED

    # Проверяем, что NER был вызван
    mock_extract_entities.assert_called_once()
    assert mock_extract_entities.call_args[1]["fragments"] == mock_fragments

    # Проверяем, что сущности были добавлены в фрагменты
    assert len(mock_fragments[0].entities) == 2
    assert mock_fragments[0].entities[0]["entity_text"] == "Воланд"

    mock_save_data.assert_called_once()
    assert mock_save_data.call_args[1]["ner_repo"] == mock_ner_repo


@pytest.mark.asyncio()
@patch("kirana.processing.pipeline.enrichment_step.generate_chunk_summaries")
@patch("kirana.processing.pipeline.coreference_step.resolve_coreferences")
@patch("kirana.processing.steps.initialization_step.initialize_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_processing")
@patch("kirana.processing.steps.initialization_step.mark_as_completed")
@patch("kirana.processing.steps.initialization_step.mark_as_failed")
@patch("kirana.processing.steps.preprocessing_step.preprocess_file")
@patch("kirana.processing.steps.parsing_step.parse_document_structure")
@patch("kirana.processing.steps.db_logging_step.save_processed_document")
@patch("kirana.processing.steps.db_logging_step.save_structural_units")
@patch("kirana.processing.steps.chunking_step.chunk_document_units")
@patch("kirana.processing.steps.vectorization_step.vectorize_data")
@patch("kirana.processing.steps.ner_step.extract_entities_from_chunks")
@patch("kirana.processing.steps.storage_step.save_processed_data")
async def test_run_processing_pipeline_ner_always_runs(
    mock_save_data: AsyncMock,
    mock_extract_entities: AsyncMock,
    mock_vectorize_data: AsyncMock,
    mock_chunk_units: AsyncMock,
    mock_save_su: AsyncMock,
    mock_save_pd: AsyncMock,
    mock_parse_doc: AsyncMock,
    mock_preprocess: AsyncMock,
    mock_mark_failed: AsyncMock,
    mock_mark_completed: AsyncMock,
    mock_mark_processing: AsyncMock,
    mock_init_proc: AsyncMock,
    mock_resolve_coref: AsyncMock,
    mock_gen_summaries: AsyncMock,
    pipeline_dependencies: PipelineDependencies,
    mock_tokenizer: MagicMock,
    mock_source_doc_repo: MagicMock,
) -> None:
    """Тест что NER вызывается при наличии чанков."""
    test_filepath = "/test/dummy.fb2"
    generated_source_id = uuid4()
    generated_processed_doc_id = uuid4()

    # Настройка моков
    mock_init_proc.return_value = (generated_source_id, test_filepath)
    mock_mark_processing.return_value = None
    mock_mark_completed.return_value = None

    def preprocess_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            context.extracted_metadata = ExtractedMetadata(
                title="Test Document",
                language="ru",
            )
            context.detected_format = "fb2"

    mock_preprocess.side_effect = preprocess_side_effect

    mock_parsed_units = [
        StructuredUnitInternal(
            db_id=uuid4(),
            unit_type="chapter",
            sequence_order=0,
            title="Chapter 1",
            text_content="Chapter 1 text",
            level=1,
            parsing_method="test",
        ),
    ]
    mock_parse_doc.return_value = mock_parsed_units

    def save_pd_side_effect(*args, **kwargs):
        context = kwargs.get("context")
        if context:
            context.processed_doc_id = generated_processed_doc_id
        return generated_processed_doc_id

    mock_save_pd.side_effect = save_pd_side_effect
    mock_save_su.return_value = None

    mock_fragments = [
        TextFragment(
            parent_unit_db_id=mock_parsed_units[0].db_id,
            processed_doc_id=generated_processed_doc_id,
            text="Test chunk text",
            sequence_order_in_unit=0,
        ),
    ]
    mock_chunk_units.return_value = mock_fragments
    mock_vectorize_data.return_value = None
    mock_save_data.return_value = None
    mock_resolve_coref.return_value = None
    mock_gen_summaries.return_value = None

    mock_llm = MagicMock()
    mock_llm.model_name = "test-model"

    # Конфигурация пайплайна без флагов NER
    pipeline_config = ProcessingPipelineConfig(
        qdrant_chunk_collection_name="test_chunks",
        process_only_chunks=True,
    )

    source_id_out, final_status_out = await run_processing_pipeline(
        filepath=test_filepath,
        pipeline_config=pipeline_config,
        dependencies=pipeline_dependencies,
        tokenizer_instance=mock_tokenizer,
        llm=mock_llm,
    )

    assert source_id_out == generated_source_id
    assert final_status_out == ProcessingStatus.COMPLETED

    # Проверяем, что NER был вызван
    mock_extract_entities.assert_called_once()


# TODO:
# - Тест на source_id_override
# - Тесты на ошибки на разных этапах (FileAccessError, ParsingError, StorageError и т.д.)
#   и проверку, что вызывается mark_as_failed
# - Тест на process_only_chunks=False (когда юниты и резюме тоже обрабатываются)
