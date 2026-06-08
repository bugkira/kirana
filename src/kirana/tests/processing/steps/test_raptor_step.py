# tests/processing/steps/test_raptor_step.py

import logging
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.language_models import BaseLanguageModel as LLM
from langchain_core.messages import AIMessage

from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.elastic_search.models import SummaryDocES
from kirana.database.postgres.repositories import ChunkRepository, StructuralUnitRepository
from kirana.processing.common.models import UnitSummaryRecord
from kirana.processing.exceptions import EnrichmentError
from kirana.processing.steps.raptor_step import (
    _build_hierarchy_tree,
    _generate_unit_summary,
    _get_chunk_summaries_for_unit,
    generate_raptor_summaries,
)

logger = logging.getLogger(__name__)


# --- Фикстуры ---


@pytest.fixture()
def mock_structural_unit_read():
    """Создает мок структурной единицы (schemas.StructuralUnitRead)."""

    def create_unit(unit_id, parent_id=None, title=None):
        unit = MagicMock()
        unit.unit_id = unit_id
        unit.parent_unit_id = parent_id
        unit.title = title or f"Unit {unit_id}"
        unit.unit_type = "chapter"
        unit.sequence_order = 0
        return unit

    return create_unit


@pytest.fixture()
def sample_units_hierarchy(mock_structural_unit_read):
    """Создает иерархию структурных единиц для тестов."""
    root_id = uuid4()
    child1_id = uuid4()
    child2_id = uuid4()
    grandchild_id = uuid4()

    return [
        mock_structural_unit_read(root_id, None, "Root"),
        mock_structural_unit_read(child1_id, root_id, "Child 1"),
        mock_structural_unit_read(child2_id, root_id, "Child 2"),
        mock_structural_unit_read(grandchild_id, child1_id, "Grandchild"),
    ]


@pytest.fixture()
def mock_llm() -> MagicMock:
    """Создает мок LLM для тестов (возвращает AIMessage с content, как ChatOpenAI)."""
    llm = MagicMock(spec=LLM)
    llm.model_name = "test-model"
    llm.model = "test-model"

    async def mock_ainvoke(messages):
        if isinstance(messages, list):
            return AIMessage(content="Generated unit summary")
        return "Generated unit summary"

    llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    return llm


@pytest.fixture()
def mock_chunk_read():
    """Создает мок чанка (schemas.ChunkRead)."""

    def create_chunk(chunk_id, unit_id):
        chunk = MagicMock()
        chunk.chunk_id = chunk_id
        chunk.unit_id = unit_id
        return chunk

    return create_chunk


# --- Тесты для _build_hierarchy_tree ---


def test_build_hierarchy_tree(sample_units_hierarchy) -> None:
    """Тест построения дерева иерархии."""

    tree, units_dict, leaf_ids = _build_hierarchy_tree(sample_units_hierarchy)

    # Проверяем дерево
    root_id = sample_units_hierarchy[0].unit_id
    child1_id = sample_units_hierarchy[1].unit_id
    child2_id = sample_units_hierarchy[2].unit_id
    grandchild_id = sample_units_hierarchy[3].unit_id

    assert root_id in tree
    assert len(tree[root_id]) == 2  # Два ребенка у root
    assert child1_id in tree[root_id]
    assert child2_id in tree[root_id]

    assert child1_id in tree
    assert len(tree[child1_id]) == 1  # Один ребенок у child1
    assert grandchild_id in tree[child1_id]

    # Проверяем словарь единиц
    assert len(units_dict) == 4

    # Проверяем листовые узлы (child2 и grandchild)
    assert len(leaf_ids) == 2
    assert child2_id in leaf_ids
    assert grandchild_id in leaf_ids


# --- Тесты для _get_chunk_summaries_for_unit ---


@pytest.mark.asyncio()
async def test_get_chunk_summaries_for_unit_success(mock_chunk_read) -> None:
    """Тест получения резюме чанков для юнита."""

    unit_id = uuid4()
    chunk1_id = uuid4()
    chunk2_id = uuid4()

    # Создаем моки
    mock_chunk_repo = MagicMock(spec=ChunkRepository)
    mock_chunk_repo.list_by_unit = AsyncMock(
        return_value=[
            mock_chunk_read(chunk1_id, unit_id),
            mock_chunk_read(chunk2_id, unit_id),
        ]
    )

    mock_es_client = MagicMock(spec=ElasticsearchClient)
    mock_es_client.search_summaries = AsyncMock(
        side_effect=[
            [
                SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=chunk1_id,
                    summarized_object_type="chunk",
                    summary_text="Summary 1",
                    summary_model_name="test-model",
                )
            ],
            [
                SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=chunk2_id,
                    summarized_object_type="chunk",
                    summary_text="Summary 2",
                    summary_model_name="test-model",
                )
            ],
        ]
    )

    summaries = await _get_chunk_summaries_for_unit(
        unit_id=unit_id,
        chunk_repo=mock_chunk_repo,
        es_client=mock_es_client,
    )

    assert len(summaries) == 2
    assert "Summary 1" in summaries
    assert "Summary 2" in summaries


@pytest.mark.asyncio()
async def test_get_chunk_summaries_for_unit_no_chunks() -> None:
    """Тест получения резюме для юнита без чанков."""

    unit_id = uuid4()

    mock_chunk_repo = MagicMock(spec=ChunkRepository)
    mock_chunk_repo.list_by_unit = AsyncMock(return_value=[])

    mock_es_client = MagicMock(spec=ElasticsearchClient)

    summaries = await _get_chunk_summaries_for_unit(
        unit_id=unit_id,
        chunk_repo=mock_chunk_repo,
        es_client=mock_es_client,
    )

    assert summaries == []
    mock_es_client.search_summaries.assert_not_called()


# --- Тесты для _generate_unit_summary ---


@pytest.mark.asyncio()
async def test_generate_unit_summary_success(mock_llm: MagicMock) -> None:
    """Тест генерации резюме для юнита."""

    unit_id = uuid4()
    child_summaries = ["Summary 1", "Summary 2", "Summary 3"]

    summary = await _generate_unit_summary(
        unit_id=unit_id,
        unit_title="Test Unit",
        child_summaries=child_summaries,
        llm=mock_llm,
        max_length=200,
    )

    assert summary == "Generated unit summary"
    assert mock_llm.ainvoke.called

    # Проверяем, что промпт содержит заголовок и резюме дочерних элементов
    call_args = mock_llm.ainvoke.call_args[0][0]
    # call_args может быть HumanMessage объектом или строкой
    call_content = call_args.content if hasattr(call_args, "content") else str(call_args)
    assert "Test Unit" in call_content
    assert "Summary 1" in call_content


@pytest.mark.asyncio()
async def test_generate_unit_summary_empty_child_summaries(mock_llm: MagicMock) -> None:
    """Тест генерации резюме для юнита без дочерних резюме."""

    unit_id = uuid4()

    summary = await _generate_unit_summary(
        unit_id=unit_id,
        unit_title="Test Unit",
        child_summaries=[],
        llm=mock_llm,
        max_length=200,
    )

    assert summary == ""
    mock_llm.ainvoke.assert_not_called()


@pytest.mark.asyncio()
async def test_generate_unit_summary_llm_error() -> None:
    """Тест обработки ошибок LLM при генерации резюме."""

    mock_llm = MagicMock(spec=LLM)
    mock_llm.ainvoke = AsyncMock(side_effect=Exception("LLM error"))

    unit_id = uuid4()

    with pytest.raises(EnrichmentError):
        await _generate_unit_summary(
            unit_id=unit_id,
            unit_title="Test Unit",
            child_summaries=["Summary 1"],
            llm=mock_llm,
            max_length=200,
        )


# --- Тесты для generate_raptor_summaries ---


@pytest.mark.asyncio()
async def test_generate_raptor_summaries_success(
    sample_units_hierarchy, mock_llm: MagicMock, mock_chunk_read
) -> None:
    """Тест полного RAPTOR процесса."""

    processed_doc_id = uuid4()
    sample_units_hierarchy[0].unit_id
    sample_units_hierarchy[1].unit_id
    child2_id = sample_units_hierarchy[2].unit_id
    grandchild_id = sample_units_hierarchy[3].unit_id

    # Создаем моки репозиториев
    mock_structural_unit_repo = MagicMock(spec=StructuralUnitRepository)
    mock_structural_unit_repo.list_by_document = AsyncMock(return_value=sample_units_hierarchy)

    # Создаем маппинг unit_id -> chunk_id и chunk_id -> summary_text
    chunk_id_for_child2 = uuid4()
    chunk_id_for_grandchild = uuid4()
    chunk_summaries_map = {
        chunk_id_for_child2: "Child 2 chunk summary",
        chunk_id_for_grandchild: "Grandchild chunk summary",
    }

    mock_chunk_repo = MagicMock(spec=ChunkRepository)

    # Для листовых узлов (child2 и grandchild) возвращаем чанки с известными chunk_id
    async def list_by_unit_side_effect(unit_id):
        if unit_id == child2_id:
            return [mock_chunk_read(chunk_id_for_child2, unit_id)]
        elif unit_id == grandchild_id:
            return [mock_chunk_read(chunk_id_for_grandchild, unit_id)]
        return []

    mock_chunk_repo.list_by_unit = AsyncMock(side_effect=list_by_unit_side_effect)

    # Мок ES клиента
    mock_es_client = MagicMock(spec=ElasticsearchClient)

    async def search_summaries_side_effect(summarized_object_id, summarized_object_type):
        if summarized_object_type == "chunk":
            # Для чанков возвращаем резюме по chunk_id
            chunk_id = summarized_object_id
            if chunk_id in chunk_summaries_map:
                return [
                    SummaryDocES(
                        summary_id=uuid4(),
                        summarized_object_id=chunk_id,
                        summarized_object_type="chunk",
                        summary_text=chunk_summaries_map[chunk_id],
                        summary_model_name="test-model",
                    )
                ]
        return []

    mock_es_client.search_summaries = AsyncMock(side_effect=search_summaries_side_effect)
    mock_es_client.index_summary = AsyncMock(return_value=True)

    # Запускаем RAPTOR
    result = await generate_raptor_summaries(
        processed_doc_id=processed_doc_id,
        structural_unit_repo=mock_structural_unit_repo,
        chunk_repo=mock_chunk_repo,
        es_client=mock_es_client,
        llm=mock_llm,
        max_length=200,
    )

    # Результат — список UnitSummaryRecord
    assert isinstance(result, list)
    assert len(result) > 0
    for rec in result:
        assert isinstance(rec, UnitSummaryRecord)
        assert rec.unit_id is not None
        assert rec.text
        assert isinstance(rec.hierarchy_level, int)

    # Проверяем, что index_summary был вызван
    assert mock_es_client.index_summary.called


@pytest.mark.asyncio()
async def test_generate_raptor_summaries_no_units(mock_llm: MagicMock) -> None:
    """Тест RAPTOR для документа без структурных единиц."""

    processed_doc_id = uuid4()

    mock_structural_unit_repo = MagicMock(spec=StructuralUnitRepository)
    mock_structural_unit_repo.list_by_document = AsyncMock(return_value=[])

    mock_chunk_repo = MagicMock(spec=ChunkRepository)
    mock_es_client = MagicMock(spec=ElasticsearchClient)

    result = await generate_raptor_summaries(
        processed_doc_id=processed_doc_id,
        structural_unit_repo=mock_structural_unit_repo,
        chunk_repo=mock_chunk_repo,
        es_client=mock_es_client,
        llm=mock_llm,
        max_length=200,
    )

    assert result == []
    mock_llm.ainvoke.assert_not_called()


@pytest.mark.asyncio()
async def test_generate_raptor_summaries_one_unit_one_chunk(
    mock_structural_unit_read, mock_llm: MagicMock, mock_chunk_read
) -> None:
    """Граничный случай: один юнит, один чанк — RAPTOR завершается без падения (уровень 3 плана)."""
    unit_id = uuid4()
    chunk_id = uuid4()
    one_unit = [mock_structural_unit_read(unit_id, None, "Single chapter")]

    mock_structural_unit_repo = MagicMock(spec=StructuralUnitRepository)
    mock_structural_unit_repo.list_by_document = AsyncMock(return_value=one_unit)

    mock_chunk_repo = MagicMock(spec=ChunkRepository)
    mock_chunk_repo.list_by_unit = AsyncMock(return_value=[mock_chunk_read(chunk_id, unit_id)])

    mock_es_client = MagicMock(spec=ElasticsearchClient)
    mock_es_client.search_summaries = AsyncMock(
        return_value=[
            SummaryDocES(
                summary_id=uuid4(),
                summarized_object_id=chunk_id,
                summarized_object_type="chunk",
                summary_text="Single chunk summary",
                summary_model_name="test-model",
            )
        ]
    )
    mock_es_client.index_summary = AsyncMock(return_value=True)

    result = await generate_raptor_summaries(
        processed_doc_id=uuid4(),
        structural_unit_repo=mock_structural_unit_repo,
        chunk_repo=mock_chunk_repo,
        es_client=mock_es_client,
        llm=mock_llm,
        max_length=200,
    )

    assert len(result) == 1
    rec = result[0]
    assert isinstance(rec, UnitSummaryRecord)
    assert rec.unit_id == unit_id
    assert rec.text
    assert rec.hierarchy_level >= 0
    assert rec.child_chunk_ids is not None
    assert len(rec.child_chunk_ids) == 1
    assert rec.child_chunk_ids[0] == chunk_id
    mock_es_client.index_summary.assert_called()
