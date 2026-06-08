from uuid import uuid4  # Импортируем для генерации UUID, если потребуется для фильтров

import pytest

from kirana.database import schemas

# Импортируем репозитории, которые хотим протестировать
from kirana.database.postgres.repositories import (
    ChunkRepository,
    InternalLinkRepository,
    NamedEntityMentionRepository,
    ProcessedDocumentRepository,
    SourceDocumentRepository,
    StructuralUnitRepository,
)


# Используем декоратор pytest.mark.asyncio для асинхронных тестовых функций
@pytest.mark.asyncio()
async def test_list_source_documents_empty(
    source_doc_repo: SourceDocumentRepository,
) -> None:
    """
    Тест: проверяем, что list() для SourceDocumentRepository возвращает пустой список
    на чистой БД.
    """
    # Вызываем метод list репозитория (фикстура 'source_doc_repo' уже содержит сессию)
    result = await source_doc_repo.list()
    # Проверяем, что результат - это список
    assert isinstance(result, list)
    # Проверяем, что список пуст
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_source_document_update_indexing_status(
    source_doc_repo: SourceDocumentRepository,
) -> None:
    """Тест update_indexing_status для SourceDocumentRepository."""
    source = await source_doc_repo.create(
        doc_in=schemas.SourceDocumentCreate(filepath="/tmp/test_indexing.fb2"),
    )
    assert source is not None
    updated = await source_doc_repo.update_indexing_status(
        source_id=source.source_id,
        indexing_status="metadata_saved",
        indexing_error=None,
    )
    assert updated is not None
    assert updated.indexing_status == "metadata_saved"
    doc = await source_doc_repo.get(source_id=source.source_id)
    assert doc is not None
    assert doc.indexing_status == "metadata_saved"
    assert doc.indexing_updated_at is not None


@pytest.mark.asyncio()
async def test_source_document_update_pipeline_stage(
    source_doc_repo: SourceDocumentRepository,
) -> None:
    """Тест update_pipeline_stage для SourceDocumentRepository."""
    source = await source_doc_repo.create(
        doc_in=schemas.SourceDocumentCreate(filepath="/tmp/test_stage.fb2"),
    )
    assert source is not None
    updated = await source_doc_repo.update_pipeline_stage(
        source_id=source.source_id,
        pipeline_stage="vectorization_enrichment",
    )
    assert updated is not None
    assert updated.pipeline_stage == "vectorization_enrichment"
    doc = await source_doc_repo.get(source_id=source.source_id)
    assert doc is not None
    assert doc.pipeline_stage == "vectorization_enrichment"
    cleared = await source_doc_repo.update_pipeline_stage(
        source_id=source.source_id,
        pipeline_stage=None,
    )
    assert cleared is not None
    assert cleared.pipeline_stage is None


@pytest.mark.asyncio()
async def test_list_processed_documents_empty(
    processed_doc_repo_fixture: ProcessedDocumentRepository,
) -> None:  # Используем фикстуру для этого репозитория
    """
    Тест: проверяем, что list() для ProcessedDocumentRepository возвращает пустой список
    на чистой БД.
    """
    result = await processed_doc_repo_fixture.list()
    assert isinstance(result, list)
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_list_structural_units_by_doc_empty(
    structural_unit_repo_fixture: StructuralUnitRepository,
) -> None:
    """
    Тест: проверяем, что list_by_document() для StructuralUnitRepository
    возвращает пустой список для несуществующего документа.
    """
    non_existent_doc_id = uuid4()  # Генерируем случайный UUID
    result = await structural_unit_repo_fixture.list_by_document(
        processed_doc_id=non_existent_doc_id,
    )
    assert isinstance(result, list)
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_list_chunks_by_doc_empty(chunk_repo_fixture: ChunkRepository) -> None:
    """
    Тест: проверяем, что list_by_document() для ChunkRepository
    возвращает пустой список для несуществующего документа.
    """
    non_existent_doc_id = uuid4()
    result = await chunk_repo_fixture.list_by_document(
        processed_doc_id=non_existent_doc_id,
    )
    assert isinstance(result, list)
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_get_chunks_by_unit_sequence_pairs(
    source_doc_repo: SourceDocumentRepository,
    processed_doc_repo_fixture: ProcessedDocumentRepository,
    structural_unit_repo_fixture: StructuralUnitRepository,
    chunk_repo_fixture: ChunkRepository,
) -> None:
    """Тест get_chunks_by_unit_sequence_pairs: возврат чанков по списку пар (unit_id, seq)."""
    source = await source_doc_repo.create(
        doc_in=schemas.SourceDocumentCreate(filepath="/tmp/test_pairs.fb2")
    )
    processed = await processed_doc_repo_fixture.create(
        doc_in=schemas.ProcessedDocumentCreate(source_id=source.source_id, title="t", authors=[])
    )
    unit = await structural_unit_repo_fixture.create(
        unit_in=schemas.StructuralUnitCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
        )
    )
    c0 = await chunk_repo_fixture.create(
        chunk_in=schemas.ChunkCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_id=unit.unit_id,
            sequence_order_in_unit=0,
        )
    )
    c1 = await chunk_repo_fixture.create(
        chunk_in=schemas.ChunkCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_id=unit.unit_id,
            sequence_order_in_unit=1,
        )
    )
    pairs = [(unit.unit_id, 0), (unit.unit_id, 1)]
    result = await chunk_repo_fixture.get_chunks_by_unit_sequence_pairs(pairs)
    assert len(result) == 2
    chunk_ids = {r.chunk_id for r in result}
    assert c0.chunk_id in chunk_ids
    assert c1.chunk_id in chunk_ids
    seqs = {r.sequence_order_in_unit for r in result}
    assert 0 in seqs
    assert 1 in seqs

    empty_result = await chunk_repo_fixture.get_chunks_by_unit_sequence_pairs([])
    assert empty_result == []


@pytest.mark.asyncio()
async def test_list_mentions_by_doc_empty(
    mention_repo_fixture: NamedEntityMentionRepository,
) -> None:
    """
    Тест: проверяем, что list_by_document() для NamedEntityMentionRepository
    возвращает пустой список для несуществующего документа.
    """
    non_existent_doc_id = uuid4()
    result = await mention_repo_fixture.list_by_document(
        processed_doc_id=non_existent_doc_id,
    )
    assert isinstance(result, list)
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_list_links_by_source_chunk_empty(
    link_repo_fixture: InternalLinkRepository,
) -> None:
    """
    Тест: проверяем, что list_by_source_chunk() для InternalLinkRepository
    возвращает пустой список для несуществующего чанка.
    """
    non_existent_chunk_id = uuid4()
    result = await link_repo_fixture.list_by_source_chunk(
        source_chunk_id=non_existent_chunk_id,
    )
    assert isinstance(result, list)
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_processed_document_update_and_delete(
    source_doc_repo: SourceDocumentRepository,
    processed_doc_repo_fixture: ProcessedDocumentRepository,
) -> None:
    """Тест update/delete для ProcessedDocumentRepository."""
    source = await source_doc_repo.create(
        doc_in=schemas.SourceDocumentCreate(
            filepath="/tmp/test.fb2",
            original_filename="test.fb2",
            original_format="fb2",
        )
    )
    processed = await processed_doc_repo_fixture.create(
        doc_in=schemas.ProcessedDocumentCreate(
            source_id=source.source_id,
            title="old",
            authors=[],
        )
    )

    updated = await processed_doc_repo_fixture.update(
        processed_doc_id=processed.processed_doc_id,
        doc_update=schemas.ProcessedDocumentUpdate(title="new"),
    )
    assert updated is not None
    assert updated.title == "new"

    deleted = await processed_doc_repo_fixture.delete(processed_doc_id=processed.processed_doc_id)
    assert deleted is not None
    assert deleted.processed_doc_id == processed.processed_doc_id


@pytest.mark.asyncio()
async def test_structural_unit_hierarchy_update_delete(
    source_doc_repo: SourceDocumentRepository,
    processed_doc_repo_fixture: ProcessedDocumentRepository,
    structural_unit_repo_fixture: StructuralUnitRepository,
) -> None:
    """Тест дерева/обновления/удаления для StructuralUnitRepository."""
    source = await source_doc_repo.create(
        doc_in=schemas.SourceDocumentCreate(filepath="/tmp/test2.fb2")
    )
    processed = await processed_doc_repo_fixture.create(
        doc_in=schemas.ProcessedDocumentCreate(source_id=source.source_id, title="t", authors=[])
    )
    root = await structural_unit_repo_fixture.create(
        unit_in=schemas.StructuralUnitCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
            title="root",
            parent_unit_id=None,
        )
    )
    child = await structural_unit_repo_fixture.create(
        unit_in=schemas.StructuralUnitCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_type="section",
            sequence_order=1,
            title="child",
            parent_unit_id=root.unit_id,
        )
    )

    tree = await structural_unit_repo_fixture.get_hierarchy(
        processed_doc_id=processed.processed_doc_id
    )
    assert len(tree) == 1
    assert tree[0].unit_id == root.unit_id
    assert len(tree[0].children) == 1
    assert tree[0].children[0].unit_id == child.unit_id

    # get_many_by_unit_ids: возврат списка юнитов по списку unit_id
    many = await structural_unit_repo_fixture.get_many_by_unit_ids(
        unit_ids=[root.unit_id, child.unit_id]
    )
    assert len(many) == 2
    unit_ids_returned = {u.unit_id for u in many}
    assert unit_ids_returned == {root.unit_id, child.unit_id}

    updated = await structural_unit_repo_fixture.update(
        unit_id=child.unit_id,
        unit_update=schemas.StructuralUnitUpdate(title="child2"),
    )
    assert updated is not None
    assert updated.title == "child2"

    deleted = await structural_unit_repo_fixture.delete(unit_id=child.unit_id)
    assert deleted is not None
    assert deleted.unit_id == child.unit_id


@pytest.mark.asyncio()
async def test_chunk_update_and_delete(
    source_doc_repo: SourceDocumentRepository,
    processed_doc_repo_fixture: ProcessedDocumentRepository,
    structural_unit_repo_fixture: StructuralUnitRepository,
    chunk_repo_fixture: ChunkRepository,
) -> None:
    """Тест update/delete для ChunkRepository."""
    source = await source_doc_repo.create(
        doc_in=schemas.SourceDocumentCreate(filepath="/tmp/test3.fb2")
    )
    processed = await processed_doc_repo_fixture.create(
        doc_in=schemas.ProcessedDocumentCreate(source_id=source.source_id, title="t", authors=[])
    )
    unit = await structural_unit_repo_fixture.create(
        unit_in=schemas.StructuralUnitCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
        )
    )
    chunk = await chunk_repo_fixture.create(
        chunk_in=schemas.ChunkCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_id=unit.unit_id,
            sequence_order_in_unit=0,
            token_count=None,
        )
    )
    updated = await chunk_repo_fixture.update(
        chunk_id=chunk.chunk_id,
        chunk_update=schemas.ChunkUpdate(token_count=123),
    )
    assert updated is not None
    assert updated.token_count == 123

    deleted = await chunk_repo_fixture.delete(chunk_id=chunk.chunk_id)
    assert deleted is not None
    assert deleted.chunk_id == chunk.chunk_id


@pytest.mark.asyncio()
async def test_mention_and_link_delete(
    source_doc_repo: SourceDocumentRepository,
    processed_doc_repo_fixture: ProcessedDocumentRepository,
    structural_unit_repo_fixture: StructuralUnitRepository,
    chunk_repo_fixture: ChunkRepository,
    mention_repo_fixture: NamedEntityMentionRepository,
    link_repo_fixture: InternalLinkRepository,
) -> None:
    """Тест delete для NamedEntityMentionRepository и InternalLinkRepository."""
    source = await source_doc_repo.create(
        doc_in=schemas.SourceDocumentCreate(filepath="/tmp/test4.fb2")
    )
    processed = await processed_doc_repo_fixture.create(
        doc_in=schemas.ProcessedDocumentCreate(source_id=source.source_id, title="t", authors=[])
    )
    unit = await structural_unit_repo_fixture.create(
        unit_in=schemas.StructuralUnitCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
        )
    )
    c1 = await chunk_repo_fixture.create(
        chunk_in=schemas.ChunkCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_id=unit.unit_id,
            sequence_order_in_unit=0,
        )
    )
    c2 = await chunk_repo_fixture.create(
        chunk_in=schemas.ChunkCreate(
            processed_doc_id=processed.processed_doc_id,
            unit_id=unit.unit_id,
            sequence_order_in_unit=1,
        )
    )

    mention = await mention_repo_fixture.create(
        mention_in=schemas.NamedEntityMentionCreate(
            chunk_id=c1.chunk_id,
            entity_text="X",
            entity_type="PERSON",
        )
    )
    deleted_mention = await mention_repo_fixture.delete(mention_id=mention.mention_id)
    assert deleted_mention is not None
    assert deleted_mention.mention_id == mention.mention_id

    link = await link_repo_fixture.create(
        link_in=schemas.InternalLinkCreate(
            source_chunk_id=c1.chunk_id,
            target_chunk_id=c2.chunk_id,
            link_type="explicit",
        )
    )
    deleted_link = await link_repo_fixture.delete(link_id=link.link_id)
    assert deleted_link is not None
    assert deleted_link.link_id == link.link_id
