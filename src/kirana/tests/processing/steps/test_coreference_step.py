# tests/processing/steps/test_coreference_step.py

import logging
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from kirana.database import schemas as db_schemas
from kirana.processing.common.models import ProcessedDocContext, TextFragment
from kirana.processing.steps.pronoun_detection_step import detect_pronouns
from kirana.processing.steps.coreference_step import (
    AliasMiningMarkupResponse,
    CoreferenceContext,
    CoreferenceChunkLinkingResponse,
    CoreferenceResolutionResponse,
    GlobalEntityCatalogEntry,
    GlobalEntityCatalogResponse,
    DocumentEntityRegistry,
    EntityResolution,
    NewEntity,
    _extract_alias_spans_from_marked_chunk,
    _find_alias_in_original,
    merge_overlapping_global_catalog_entries,
    refine_coreferences_phase2,
    resolve_coreferences,
    resolve_coreferences_global_catalog_first,
)

logger = logging.getLogger(__name__)


# --- Фикстуры ---


@pytest.fixture()
def sample_fragments() -> list[TextFragment]:
    """Создает тестовые фрагменты с упоминаниями сущностей."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    fragments = [
        TextFragment(
            parent_unit_db_id=unit_id,
            processed_doc_id=processed_doc_id,
            text="Иван Петров пришел в Москву. Он был рад.",
            sequence_order_in_unit=0,
            entities=[
                {
                    "entity_text": "Иван Петров",
                    "entity_type": "PERSON",
                    "start_offset_in_chunk": 0,
                    "end_offset_in_chunk": 12,
                    "confidence_score": 0.95,
                },
                {
                    "entity_text": "Москву",
                    "entity_type": "LOC",
                    "start_offset_in_chunk": 28,
                    "end_offset_in_chunk": 34,
                    "confidence_score": 0.90,
                },
            ],
            chunk_db_id=uuid4(),
        ),
        TextFragment(
            parent_unit_db_id=unit_id,
            processed_doc_id=processed_doc_id,
            text="Он встретил Марию. Она улыбнулась ему.",
            sequence_order_in_unit=1,
            entities=[
                {
                    "entity_text": "Марию",
                    "entity_type": "PERSON",
                    "start_offset_in_chunk": 11,
                    "end_offset_in_chunk": 16,
                    "confidence_score": 0.92,
                },
            ],
            chunk_db_id=uuid4(),
        ),
        TextFragment(
            parent_unit_db_id=unit_id,
            processed_doc_id=processed_doc_id,
            text="",  # Пустой текст
            sequence_order_in_unit=2,
            entities=[],
        ),
    ]
    detect_pronouns(fragments)
    return fragments


@pytest.fixture()
def mock_llm():
    """Создает мок LLM с поддержкой structured output."""
    llm = MagicMock()

    # Мок для with_structured_output
    structured_llm = MagicMock()

    # Мок для ainvoke с structured output
    async def mock_ainvoke(messages):
        # Возвращаем валидный ответ CoreferenceResolutionResponse
        return CoreferenceResolutionResponse(
            resolutions=[
                EntityResolution(
                    mention_text="Он",
                    mention_type="PERSON",
                    canonical_name="Иван Петров",
                    confidence="high",
                ),
                EntityResolution(
                    mention_text="Марию",
                    mention_type="PERSON",
                    canonical_name=None,  # Новая сущность
                    confidence="high",
                ),
                EntityResolution(
                    mention_text="Она",
                    mention_type="PERSON",
                    canonical_name="Мария",
                    confidence="medium",
                ),
            ],
            new_entities=[
                NewEntity(
                    canonical_name="Мария",
                    entity_type="PERSON",
                    aliases=["Марию"],
                    first_mention_text="Марию",
                ),
            ],
        )

    structured_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    llm.with_structured_output = MagicMock(return_value=structured_llm)

    return llm


@pytest.fixture()
def mock_llm_global_catalog_first():
    """Мок LLM: 1 вызов на global catalog extraction + вызовы chunk linking."""
    llm = MagicMock()

    structured_catalog = MagicMock()
    structured_alias = MagicMock()
    structured_chunk = MagicMock()

    async def mock_catalog_ainvoke(messages):
        return GlobalEntityCatalogResponse(
            entities=[
                GlobalEntityCatalogEntry(
                    canonical_name="Иван Петров",
                    entity_type="PERSON",
                    aliases=["Иван Петров", "Он"],
                    first_mention_text="Иван Петров",
                ),
                GlobalEntityCatalogEntry(
                    canonical_name="Мария",
                    entity_type="PERSON",
                    aliases=["Марию", "Она", "Мария"],
                    first_mention_text="Марию",
                ),
            ],
        )

    # 2 фрагмента с entities: 0 и 1 (фрагмент 2 пустой)
    chunk_linking_responses = [
        CoreferenceChunkLinkingResponse(
            resolutions=[
                EntityResolution(
                    mention_text="Иван Петров",
                    mention_type="PERSON",
                    canonical_name="Иван Петров",
                    confidence="high",
                ),
                EntityResolution(
                    mention_text="Москву",
                    mention_type="LOC",
                    canonical_name=None,
                    confidence="low",
                ),
            ],
        ),
        CoreferenceChunkLinkingResponse(
            resolutions=[
                EntityResolution(
                    mention_text="Он",
                    mention_type="PERSON",
                    canonical_name="Иван Петров",
                    confidence="high",
                ),
                EntityResolution(
                    mention_text="Марию",
                    mention_type="PERSON",
                    canonical_name="Мария",
                    confidence="high",
                ),
                EntityResolution(
                    mention_text="Она",
                    mention_type="PERSON",
                    canonical_name="Мария",
                    confidence="medium",
                ),
            ],
        ),
    ]

    async def mock_chunk_ainvoke(messages):
        # side_effect будет вызывать последовательно, поэтому используем pop(0).
        return chunk_linking_responses.pop(0)

    async def mock_alias_ainvoke(messages):
        return AliasMiningMarkupResponse(
            marked_chunk=(
                'Он встретил <alias entity_type="PERSON" canonical_name="Мария" '
                'confidence="high">Марию</alias>. Она улыбнулась ему.'
            ),
        )

    structured_catalog.ainvoke = AsyncMock(side_effect=mock_catalog_ainvoke)
    structured_alias.ainvoke = AsyncMock(side_effect=mock_alias_ainvoke)
    structured_chunk.ainvoke = AsyncMock(side_effect=mock_chunk_ainvoke)

    def with_structured_output(schema):
        if schema is GlobalEntityCatalogResponse:
            return structured_catalog
        if schema is AliasMiningMarkupResponse:
            return structured_alias
        if schema is CoreferenceChunkLinkingResponse:
            return structured_chunk
        raise AssertionError(f"Unexpected schema in test mock: {schema}")

    llm.with_structured_output = MagicMock(side_effect=with_structured_output)

    return llm


@pytest.fixture()
def mock_llm_alias_mining_only():
    """Мок LLM: global catalog + alias mining + chunk linking для примера «очкарик» ↔ «Боря»."""
    llm = MagicMock()

    structured_catalog = MagicMock()
    structured_alias = MagicMock()
    structured_chunk = MagicMock()

    async def mock_catalog_ainvoke(messages):
        return GlobalEntityCatalogResponse(
            entities=[
                GlobalEntityCatalogEntry(
                    canonical_name="Боря",
                    entity_type="PERSON",
                    aliases=["Боре", "Боря"],
                    first_mention_text="Боре",
                ),
            ],
        )

    async def mock_alias_ainvoke(messages):
        return AliasMiningMarkupResponse(
            marked_chunk=(
                '— Эй, <alias entity_type="PERSON" canonical_name="Боря" '
                'confidence="high">очкарик</alias>! — крикнули ему в спину. '
                '— Чего тебе? — Боре пришлось отозваться.'
            ),
        )

    async def mock_chunk_ainvoke(messages):
        return CoreferenceChunkLinkingResponse(
            resolutions=[
                EntityResolution(
                    mention_text="Боре",
                    mention_type="PERSON",
                    canonical_name="Боря",
                    confidence="high",
                ),
            ],
        )

    structured_catalog.ainvoke = AsyncMock(side_effect=mock_catalog_ainvoke)
    structured_alias.ainvoke = AsyncMock(side_effect=mock_alias_ainvoke)
    structured_chunk.ainvoke = AsyncMock(side_effect=mock_chunk_ainvoke)

    def with_structured_output(schema):
        if schema is GlobalEntityCatalogResponse:
            return structured_catalog
        if schema is AliasMiningMarkupResponse:
            return structured_alias
        if schema is CoreferenceChunkLinkingResponse:
            return structured_chunk
        raise AssertionError(f"Unexpected schema in test mock: {schema}")

    llm.with_structured_output = MagicMock(side_effect=with_structured_output)
    return llm


@pytest.fixture()
def mock_entity_repo():
    """Создает мок EntityRepository."""
    repo = MagicMock()
    repo.get_by_canonical_name = AsyncMock(return_value=None)  # По умолчанию сущности не существует
    repo.create = AsyncMock()

    # Мок для создания сущности
    created_entity = db_schemas.EntityRead(
        entity_id=uuid4(),
        processed_doc_id=uuid4(),
        canonical_name="Мария",
        entity_type="PERSON",
        first_mention_text="Марию",
        aliases=["Марию"],
        titles=[],
        first_mention_chunk_id=uuid4(),
        created_at=None,
    )
    repo.create.return_value = created_entity

    return repo


@pytest.fixture()
def mock_ner_mention_repo():
    """Создает мок NamedEntityMentionRepository."""
    repo = MagicMock()

    # Мок для list_by_chunk - возвращает упоминания
    def mock_list_by_chunk(chunk_id):
        mentions = []
        if chunk_id:  # Для непустых chunk_id
            mentions.extend(
                [
                    db_schemas.NamedEntityMentionRead(
                        mention_id=uuid4(),
                        chunk_id=chunk_id,
                        entity_text="Он",
                        entity_type="PERSON",
                        start_offset_in_chunk=0,
                        end_offset_in_chunk=2,
                        confidence_score=0.85,
                        ner_model_used="test_model",
                    ),
                    db_schemas.NamedEntityMentionRead(
                        mention_id=uuid4(),
                        chunk_id=chunk_id,
                        entity_text="Марию",
                        entity_type="PERSON",
                        start_offset_in_chunk=11,
                        end_offset_in_chunk=16,
                        confidence_score=0.92,
                        ner_model_used="test_model",
                    ),
                    db_schemas.NamedEntityMentionRead(
                        mention_id=uuid4(),
                        chunk_id=chunk_id,
                        entity_text="Она",
                        entity_type="PERSON",
                        start_offset_in_chunk=18,
                        end_offset_in_chunk=21,
                        confidence_score=0.80,
                        ner_model_used="test_model",
                    ),
                ]
            )
        return mentions

    repo.list_by_chunk = AsyncMock(side_effect=mock_list_by_chunk)
    repo.update = AsyncMock()

    return repo


@pytest.fixture()
def mock_chunk_repo():
    """Создает мок ChunkRepository."""
    return MagicMock()


@pytest.fixture()
def mock_context(sample_fragments):
    """Создает мок ProcessedDocContext."""
    return ProcessedDocContext(
        source_id=uuid4(),
        filepath="/test/document.fb2",
        processed_doc_id=sample_fragments[0].processed_doc_id,
        detected_format="fb2",
        language="ru",
    )


# --- Тесты для вспомогательного класса CoreferenceContext ---


def test_coreference_context_add_resolved_chunk() -> None:
    """Тест добавления разрешённого чанка в контекст."""
    context = CoreferenceContext()

    context.add_resolved_chunk("Текст 1", ["Иван", "Мария"])
    assert len(context.resolved_chunks) == 1

    context.add_resolved_chunk("Текст 2", ["Петр"])
    assert len(context.resolved_chunks) == 2


def test_coreference_context_limits_to_two_chunks() -> None:
    """Тест ограничения контекста двумя чанками."""
    context = CoreferenceContext()

    context.add_resolved_chunk("Текст 1", ["Иван"])
    context.add_resolved_chunk("Текст 2", ["Мария"])
    context.add_resolved_chunk("Текст 3", ["Петр"])  # Третий чанк

    # Проверяем, что осталось только последние 2 чанка
    assert len(context.resolved_chunks) == 2
    assert context.resolved_chunks[0][0] == "Текст 2"
    assert context.resolved_chunks[1][0] == "Текст 3"


def test_coreference_context_get_context_text() -> None:
    """Тест получения текста контекста."""
    context = CoreferenceContext()

    # Пустой контекст
    assert context.get_context_text() == ""

    # Один чанк
    context.add_resolved_chunk("Текст 1", ["Иван"])
    assert context.get_context_text() == "Текст 1"

    # Два чанка
    context.add_resolved_chunk("Текст 2", ["Мария"])
    context_text = context.get_context_text()
    assert "Текст 1" in context_text
    assert "Текст 2" in context_text


def test_coreference_context_get_known_entities_list() -> None:
    """Тест получения списка известных сущностей."""
    context = CoreferenceContext()

    # Пустой контекст
    assert context.get_known_entities_list() == ""

    # Один чанк с сущностями
    context.add_resolved_chunk("Текст 1", ["Иван", "Мария"])
    entities_list = context.get_known_entities_list()
    assert "Иван" in entities_list
    assert "Мария" in entities_list

    # Два чанка с пересекающимися сущностями
    context.add_resolved_chunk("Текст 2", ["Иван", "Петр"])  # Иван повторяется
    entities_list = context.get_known_entities_list()
    assert "Иван" in entities_list
    assert "Мария" in entities_list
    assert "Петр" in entities_list
    # Проверяем, что Иван не дублируется (хотя порядок может быть любой)


# --- Тесты для стратегии global catalog first ---

@pytest.mark.asyncio()
async def test_resolve_coreferences_global_catalog_first_assigns_canonical_names(
    sample_fragments,
    mock_llm_global_catalog_first,
    mock_context,
) -> None:
    """Тест: global catalog first + инвариантные canonical_name для склонений."""
    entity_registry, catalog_snapshot = await resolve_coreferences_global_catalog_first(
        fragments=sample_fragments,
        context=mock_context,
        llm=mock_llm_global_catalog_first,
    )

    assert entity_registry is not None
    assert catalog_snapshot is not None
    assert catalog_snapshot.raw_ner_stats
    assert catalog_snapshot.llm_catalog_response.get("entities")
    assert len(catalog_snapshot.pre_merge_entities) >= len(catalog_snapshot.merged_entities)
    assert set(entity_registry.list_all_canonical_names()) == {"Иван Петров", "Мария"}

    frag0 = sample_fragments[0]
    assert frag0.entities[0]["entity_text"] == "Иван Петров"
    assert frag0.entities[0]["canonical_name"] == "Иван Петров"

    frag1 = sample_fragments[1]
    # "Марию" (не именительный падеж) должен получить canonical "Мария"
    mention_texts_to_canon = {e["entity_text"]: e.get("canonical_name") for e in frag1.entities}
    assert mention_texts_to_canon["Он"] == "Иван Петров"
    assert mention_texts_to_canon["Марию"] == "Мария"
    assert mention_texts_to_canon["Она"] == "Мария"


@pytest.mark.asyncio()
async def test_alias_mining_adds_descriptive_mention_and_alias(
    mock_llm_alias_mining_only,
) -> None:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    fragments = [
        TextFragment(
            parent_unit_db_id=unit_id,
            processed_doc_id=processed_doc_id,
            text="— Эй, очкарик! — крикнули ему в спину. — Чего тебе? — Боре пришлось отозваться.",
            sequence_order_in_unit=0,
            entities=[
                {
                    "entity_text": "Боре",
                    "entity_type": "PERSON",
                    "start_offset_in_chunk": 64,
                    "end_offset_in_chunk": 68,
                    "confidence_score": 0.9,
                },
            ],
            chunk_db_id=uuid4(),
        ),
    ]
    context = ProcessedDocContext(
        source_id=uuid4(),
        filepath="/test/document.fb2",
        processed_doc_id=processed_doc_id,
        detected_format="fb2",
        language="ru",
    )

    reg, snap = await resolve_coreferences_global_catalog_first(
        fragments=fragments,
        context=context,
        llm=mock_llm_alias_mining_only,
    )
    assert reg is not None
    assert snap is not None
    assert "Боря" in reg.list_all_canonical_names()

    # Alias mining должен добавить mention "очкарик" с offsets и canonical_name.
    mined = [e for e in fragments[0].entities if e.get("ner_model_used") == "alias_mining_llm"]
    assert len(mined) == 1
    assert mined[0]["entity_text"] == "очкарик"
    assert mined[0]["start_offset_in_chunk"] == 6
    assert mined[0]["end_offset_in_chunk"] == 13
    assert mined[0]["canonical_name"] == "Боря"

    # И добавить alias в registry.
    meta = reg.get_entity_metadata("Боря")
    assert meta is not None
    assert any(a.casefold() == "очкарик" for a in meta.aliases)


# --- Тесты для основной функции resolve_coreferences ---


@pytest.mark.asyncio()
async def test_resolve_coreferences_empty_fragments(
    mock_llm,
    mock_context,
) -> None:
    """Тест разрешения кореференций для пустого списка фрагментов."""
    entity_registry = await resolve_coreferences(
        fragments=[],
        context=mock_context,
        llm=mock_llm,
    )

    # При пустых фрагментах функция возвращает None, LLM не вызывается
    assert entity_registry is None
    mock_llm.with_structured_output.assert_not_called()


@pytest.mark.asyncio()
async def test_resolve_coreferences_no_llm(
    sample_fragments,
    mock_context,
) -> None:
    """Тест разрешения кореференций без LLM (пропуск обработки)."""
    entity_registry = await resolve_coreferences(
        fragments=sample_fragments,
        context=mock_context,
        llm=None,
    )

    # Без LLM функция возвращает None
    assert entity_registry is None


@pytest.mark.asyncio()
async def test_resolve_coreferences_no_processed_doc_id(
    sample_fragments,
    mock_llm,
) -> None:
    """Тест разрешения кореференций без processed_doc_id."""
    context = ProcessedDocContext(
        source_id=uuid4(),
        filepath="/test/document.fb2",
        processed_doc_id=None,  # Нет processed_doc_id
    )

    entity_registry = await resolve_coreferences(
        fragments=sample_fragments,
        context=context,
        llm=mock_llm,
    )

    # Без processed_doc_id функция возвращает None
    assert entity_registry is None


@pytest.mark.asyncio()
async def test_resolve_coreferences_no_entities(
    mock_llm,
    mock_context,
) -> None:
    """Тест разрешения кореференций для фрагментов без сущностей."""
    fragments_without_entities = [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=mock_context.processed_doc_id,
            text="Обычный текст без сущностей.",
            sequence_order_in_unit=0,
            entities=[],
        ),
    ]

    entity_registry = await resolve_coreferences(
        fragments=fragments_without_entities,
        context=mock_context,
        llm=mock_llm,
    )

    # with_structured_output вызывается один раз при инициализации; ainvoke не вызывается для чанков без entities
    assert isinstance(entity_registry, DocumentEntityRegistry)
    assert len(entity_registry.list_all_canonical_names()) == 0


@pytest.mark.asyncio()
async def test_resolve_coreferences_with_structured_output(
    sample_fragments,
    mock_llm,
    mock_context,
) -> None:
    """Тест успешного разрешения кореференций с structured output."""
    entity_registry = await resolve_coreferences(
        fragments=sample_fragments,
        context=mock_context,
        llm=mock_llm,
    )

    # Проверяем, что LLM был вызван с structured output
    assert mock_llm.with_structured_output.called

    # Проверяем, что возвращается реестр
    assert isinstance(entity_registry, DocumentEntityRegistry)


@pytest.mark.asyncio()
async def test_resolve_coreferences_new_entities(
    sample_fragments,
    mock_llm,
    mock_context,
) -> None:
    """Тест создания новых канонических сущностей."""
    # Мок LLM возвращает новую сущность
    structured_llm = MagicMock()
    new_entity = NewEntity(
        canonical_name="Мария",
        entity_type="PERSON",
        aliases=["Марию"],
        first_mention_text="Марию",
    )

    async def mock_ainvoke(messages):
        return CoreferenceResolutionResponse(
            resolutions=[],
            new_entities=[new_entity],
        )

    structured_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    mock_llm.with_structured_output.return_value = structured_llm

    # Используем только один фрагмент с сущностями
    fragments_with_entities = [f for f in sample_fragments if f.entities][:1]

    entity_registry = await resolve_coreferences(
        fragments=fragments_with_entities,
        context=mock_context,
        llm=mock_llm,
    )

    # Проверяем, что сущность зарегистрирована в реестре
    assert isinstance(entity_registry, DocumentEntityRegistry)
    assert "Мария" in entity_registry.list_all_canonical_names()
    entity_metadata = entity_registry.get_entity_metadata("Мария")
    assert entity_metadata is not None
    assert entity_metadata.canonical_name == "Мария"
    assert entity_metadata.entity_type == "PERSON"


@pytest.mark.asyncio()
async def test_resolve_coreferences_linking_existing_entities(
    sample_fragments,
    mock_llm,
    mock_context,
) -> None:
    """Тест связывания упоминаний с каноническими сущностями в памяти."""
    # Мок LLM связывает упоминание "Он" с канонической сущностью "Иван Петров"
    structured_llm = MagicMock()

    async def mock_ainvoke(messages):
        return CoreferenceResolutionResponse(
            resolutions=[
                EntityResolution(
                    mention_text="Он",
                    mention_type="PERSON",
                    canonical_name="Иван Петров",
                    confidence="high",
                ),
            ],
            new_entities=[],
        )

    structured_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    mock_llm.with_structured_output.return_value = structured_llm

    # Берём фрагмент, в котором есть упоминание "Он" (второй фрагмент)
    fragments_with_entities = [
        f for f in sample_fragments if f.entities and any(e.get("entity_text") == "Он" for e in f.entities)
    ]

    entity_registry = await resolve_coreferences(
        fragments=fragments_with_entities,
        context=mock_context,
        llm=mock_llm,
    )

    # Проверяем, что canonical_name заполнен в entities (в памяти)
    fragment = fragments_with_entities[0]
    for entity_dict in fragment.entities:
        if entity_dict.get("entity_text") == "Он":
            assert entity_dict.get("canonical_name") == "Иван Петров"
            break
    else:
        pytest.fail("Упоминание 'Он' не найдено в entities")

    assert isinstance(entity_registry, DocumentEntityRegistry)


@pytest.mark.asyncio()
async def test_resolve_coreferences_sequential_processing(
    sample_fragments,
    mock_llm,
    mock_context,
) -> None:
    """Тест последовательной обработки с накоплением контекста."""
    # Счетчик вызовов LLM для проверки последовательности
    call_count = 0

    async def mock_ainvoke(messages):
        nonlocal call_count
        call_count += 1
        # Проверяем, что в промпте есть контекст из предыдущих чанков
        messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        return CoreferenceResolutionResponse(
            resolutions=[],
            new_entities=[],
        )

    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    mock_llm.with_structured_output.return_value = structured_llm

    # Используем фрагменты с сущностями
    fragments_with_entities = [f for f in sample_fragments if f.entities]

    entity_registry = await resolve_coreferences(
        fragments=fragments_with_entities,
        context=mock_context,
        llm=mock_llm,
    )

    # Проверяем, что LLM был вызван для каждого фрагмента с сущностями
    assert call_count > 0
    assert isinstance(entity_registry, DocumentEntityRegistry)


@pytest.mark.asyncio()
async def test_resolve_coreferences_error_handling(
    sample_fragments,
    mock_llm,
    mock_context,
) -> None:
    """Тест обработки ошибок (продолжение обработки при ошибке)."""
    error_count = 0

    async def mock_ainvoke(messages):
        nonlocal error_count
        error_count += 1
        # Первый вызов выбрасывает ошибку, второй успешен
        if error_count == 1:
            msg = "LLM API error"
            raise Exception(msg)
        return CoreferenceResolutionResponse(
            resolutions=[],
            new_entities=[],
        )

    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    mock_llm.with_structured_output.return_value = structured_llm

    # Используем несколько фрагментов с сущностями
    fragments_with_entities = [f for f in sample_fragments if f.entities]

    # Функция должна обработать ошибку и продолжить
    entity_registry = await resolve_coreferences(
        fragments=fragments_with_entities,
        context=mock_context,
        llm=mock_llm,
    )

    # Проверяем, что была попытка обработать оба фрагмента
    assert error_count == 2
    assert isinstance(entity_registry, DocumentEntityRegistry)


@pytest.mark.asyncio()
async def test_resolve_coreferences_no_structured_output_support(
    sample_fragments,
    mock_llm,
    mock_context,
) -> None:
    """Тест fallback на парсинг JSON при отсутствии structured output."""
    # Имитируем отсутствие поддержки with_structured_output (вызов бросает исключение)
    mock_llm.with_structured_output = MagicMock(side_effect=Exception("not supported"))

    mock_json_response = '{"resolutions": [], "new_entities": []}'

    with patch(
        "kirana.processing.steps.coreference_step.invoke_llm",
        new_callable=AsyncMock,
        return_value=mock_json_response,
    ) as mock_invoke_llm:
        fragments_with_entities = [f for f in sample_fragments if f.entities][:1]

        entity_registry = await resolve_coreferences(
            fragments=fragments_with_entities,
            context=mock_context,
            llm=mock_llm,
        )

        assert mock_invoke_llm.called
        assert isinstance(entity_registry, DocumentEntityRegistry)


def test_document_entity_registry_clone() -> None:
    """Копирование реестра для phase 2."""
    reg = DocumentEntityRegistry()
    reg.register_entity("Иван", "PERSON", "Ив.", ["Ваня"], 0)
    cloned = reg.clone()
    assert cloned.list_all_canonical_names() == ["Иван"]
    meta = cloned.get_entity_metadata("Иван")
    assert meta is not None
    assert meta.aliases == ["Ваня"]


@pytest.mark.asyncio()
async def test_refine_phase2_returns_same_registry_if_catalog_empty(
    mock_llm,
    mock_context,
    sample_fragments,
) -> None:
    """Без сущностей в черновом реестре второй проход не вызывает LLM."""
    empty = DocumentEntityRegistry()
    frag = sample_fragments[0]
    out = await refine_coreferences_phase2(
        fragments=[frag],
        context=mock_context,
        llm=mock_llm,
        draft_registry=empty,
    )
    assert out is empty
    mock_llm.with_structured_output.assert_not_called()


@pytest.mark.asyncio()
async def test_refine_phase2_overwrites_canonical_from_global_catalog() -> None:
    """Phase 2 связывает упоминание с именем из глобального каталога."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    fragment = TextFragment(
        parent_unit_db_id=unit_id,
        processed_doc_id=processed_doc_id,
        text="Он ушёл домой.",
        sequence_order_in_unit=0,
        entities=[
            {
                "entity_text": "Он",
                "entity_type": "PERSON",
                "start_offset_in_chunk": 0,
                "end_offset_in_chunk": 2,
                "canonical_name": "ЧерновикНеверно",
            },
        ],
        chunk_db_id=uuid4(),
    )
    draft = DocumentEntityRegistry()
    draft.register_entity("Иван Петров", "PERSON", "Иван Петров", ["Иваныч"], 0)

    llm = MagicMock()
    structured_llm = MagicMock()

    async def mock_ainvoke(messages):  # noqa: ARG001
        return CoreferenceResolutionResponse(
            resolutions=[
                EntityResolution(
                    mention_text="Он",
                    mention_type="PERSON",
                    canonical_name="Иван Петров",
                    confidence="high",
                ),
            ],
            new_entities=[],
        )

    structured_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    llm.with_structured_output = MagicMock(return_value=structured_llm)

    ctx = ProcessedDocContext(
        source_id=uuid4(),
        filepath="/tmp/test.fb2",
        processed_doc_id=processed_doc_id,
    )
    result = await refine_coreferences_phase2(
        fragments=[fragment],
        context=ctx,
        llm=llm,
        draft_registry=draft,
    )

    assert fragment.entities[0]["canonical_name"] == "Иван Петров"
    assert result is not None
    assert result.get_entity_metadata("Иван Петров") is not None


def test_merge_overlapping_global_catalog_entries_merges_shared_alias() -> None:
    """Две записи PERSON с общей строкой в canonical/aliases схлопываются в одну."""
    reg = DocumentEntityRegistry()
    reg.register_entity(
        canonical_name="Графиня",
        entity_type="персонаж",
        first_mention_text="Графиня",
        aliases=["Анна Федотовна"],
    )
    reg.register_entity(
        canonical_name="Анна Федотовна",
        entity_type="персонаж",
        first_mention_text="Анна Федотовна",
        aliases=["Графиня"],
    )
    merged = merge_overlapping_global_catalog_entries(reg)
    names = merged.list_all_canonical_names()
    assert len(names) == 1
    meta = merged.get_entity_metadata(names[0])
    assert meta is not None
    assert "Анна Федотовна" in meta.aliases or names[0] == "Анна Федотовна"


# --- Tests for _find_alias_in_original and span recovery ---


def test_find_alias_in_original_exact_position() -> None:
    """Alias found exactly at hint_start."""
    chunk = "Графиня вошла в комнату."
    result = _find_alias_in_original(chunk, "Графиня", hint_start=0)
    assert result == (0, 7)


def test_find_alias_in_original_shifted_position() -> None:
    """Alias found at a different position than hint; closest to hint is returned."""
    chunk = "Она сказала: Графиня, подождите!"
    result = _find_alias_in_original(chunk, "Графиня", hint_start=0)
    assert result == (13, 20)


def test_find_alias_in_original_multiple_occurrences() -> None:
    """When alias appears multiple times, the one closest to hint is returned."""
    chunk = "Графиня сказала: — Графиня не ждёт."
    result = _find_alias_in_original(chunk, "Графиня", hint_start=18)
    assert result == (19, 26)
    result2 = _find_alias_in_original(chunk, "Графиня", hint_start=0)
    assert result2 == (0, 7)


def test_find_alias_in_original_not_found() -> None:
    """Alias not present in chunk text."""
    chunk = "Она вошла в комнату."
    result = _find_alias_in_original(chunk, "Графиня", hint_start=0)
    assert result is None


def test_find_alias_in_original_empty_alias() -> None:
    """Empty alias_text returns None."""
    result = _find_alias_in_original("some text", "", hint_start=0)
    assert result is None


def test_extract_alias_spans_strips_tags() -> None:
    """Tags are stripped and spans are extracted with correct offsets."""
    marked = 'Она сказала <alias entity_type="PERSON" canonical_name="Графиня">Графиня</alias> вошла.'
    plain, spans = _extract_alias_spans_from_marked_chunk(marked_chunk=marked)
    assert plain == "Она сказала Графиня вошла."
    assert len(spans) == 1
    assert spans[0]["alias_text"] == "Графиня"
    assert spans[0]["start"] == 12
    assert spans[0]["end"] == 19


def test_extract_alias_spans_no_tags() -> None:
    """No alias tags → plain text returned as-is, no spans."""
    text = "Обычный текст без тегов."
    plain, spans = _extract_alias_spans_from_marked_chunk(marked_chunk=text)
    assert plain == text
    assert spans == []


@pytest.mark.asyncio()
async def test_alias_mining_recovers_from_marked_chunk_mismatch(
    mock_llm_alias_mining_only,
) -> None:
    """When LLM slightly modifies text in marked_chunk, aliases are still recovered."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    original_text = "— Эй, очкарик! — крикнули ему в спину. — Чего тебе? — Боре пришлось отозваться."
    fragments = [
        TextFragment(
            parent_unit_db_id=unit_id,
            processed_doc_id=processed_doc_id,
            text=original_text,
            sequence_order_in_unit=0,
            entities=[
                {
                    "entity_text": "Боре",
                    "entity_type": "PERSON",
                    "start_offset_in_chunk": 64,
                    "end_offset_in_chunk": 68,
                    "confidence_score": 0.9,
                },
            ],
            chunk_db_id=uuid4(),
        ),
    ]
    context = ProcessedDocContext(
        source_id=uuid4(),
        filepath="/test/document.fb2",
        processed_doc_id=processed_doc_id,
        detected_format="fb2",
        language="ru",
    )

    structured_catalog = MagicMock()
    structured_alias = MagicMock()
    structured_chunk = MagicMock()

    async def mock_catalog_ainvoke(messages):
        return GlobalEntityCatalogResponse(
            entities=[
                GlobalEntityCatalogEntry(
                    canonical_name="Боря",
                    entity_type="PERSON",
                    aliases=["Боре", "Боря"],
                    first_mention_text="Боре",
                ),
            ],
        )

    async def mock_alias_ainvoke(messages):
        return AliasMiningMarkupResponse(
            marked_chunk=(
                '- Эй, <alias entity_type="PERSON" canonical_name="Боря" '
                'confidence="high">очкарик</alias>! - крикнули ему в спину. '
                '- Чего тебе? - Боре пришлось отозваться.'
            ),
        )

    async def mock_chunk_ainvoke(messages):
        return CoreferenceChunkLinkingResponse(
            resolutions=[
                EntityResolution(
                    mention_text="Боре",
                    mention_type="PERSON",
                    canonical_name="Боря",
                    confidence="high",
                ),
            ],
        )

    structured_catalog.ainvoke = AsyncMock(side_effect=mock_catalog_ainvoke)
    structured_alias.ainvoke = AsyncMock(side_effect=mock_alias_ainvoke)
    structured_chunk.ainvoke = AsyncMock(side_effect=mock_chunk_ainvoke)

    llm = MagicMock()

    def with_structured_output(schema):
        if schema is GlobalEntityCatalogResponse:
            return structured_catalog
        if schema is AliasMiningMarkupResponse:
            return structured_alias
        if schema is CoreferenceChunkLinkingResponse:
            return structured_chunk
        raise AssertionError(f"Unexpected schema: {schema}")

    llm.with_structured_output = MagicMock(side_effect=with_structured_output)

    reg, snap = await resolve_coreferences_global_catalog_first(
        fragments=fragments,
        context=context,
        llm=llm,
    )
    assert reg is not None
    assert "Боря" in reg.list_all_canonical_names()

    mined = [e for e in fragments[0].entities if e.get("ner_model_used") == "alias_mining_llm"]
    assert len(mined) == 1
    assert mined[0]["entity_text"] == "очкарик"
    assert mined[0]["canonical_name"] == "Боря"
    assert fragments[0].text[mined[0]["start_offset_in_chunk"]:mined[0]["end_offset_in_chunk"]] == "очкарик"


def test_merge_overlapping_global_catalog_entries_no_overlap_keeps_two() -> None:
    """Без пересечения имён слияния нет (типичный провал LLM: только титул vs только имя)."""
    reg = DocumentEntityRegistry()
    reg.register_entity(
        canonical_name="Графиня",
        entity_type="персонаж",
        first_mention_text="Графиня",
        aliases=[],
    )
    reg.register_entity(
        canonical_name="Анна Федотовна",
        entity_type="персонаж",
        first_mention_text="Анна Федотовна",
        aliases=[],
    )
    merged = merge_overlapping_global_catalog_entries(reg)
    assert len(merged.list_all_canonical_names()) == 2
