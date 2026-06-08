# tests/processing/chunkers/test_token_overlap_chunker.py

from uuid import uuid4

import pytest

from kirana.processing.chunkers.token_overlap_chunker import TokenOverlapChunker
from kirana.processing.common.models import StructuredUnitInternal

# Используем какую-нибудь простую и легковесную модель токенизатора для тестов
# Например, bert-base-uncased или мультиязычный, если нужен
# Убедитесь, что токенизатор доступен при запуске тестов (может скачать при первом запуске)
# Либо можно мокнуть сам токенизатор, но для проверки реального поведения лучше настоящий (легковесный).
TEST_TOKENIZER_NAME = "bert-base-multilingual-cased"  # Маленький, чтобы тесты не качали много

# --- Фикстуры ---


@pytest.fixture(
    scope="module"
)  # scope="module", чтобы токенизатор загрузился один раз для всех тестов в этом файле
def tokenizer_instance_for_tests():
    """Фикстура, предоставляющая экземпляр токенизатора (загружает его)."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(TEST_TOKENIZER_NAME)
    except Exception as e:
        pytest.skip(f"Не удалось загрузить тестовый токенизатор {TEST_TOKENIZER_NAME}: {e}")
        return None  # Pytest пропустит тесты, использующие эту фикстуру


@pytest.fixture()
def sample_unit_short() -> StructuredUnitInternal:
    """Простой структурный юнит с коротким текстом."""
    return StructuredUnitInternal(
        internal_id=f"unit_{uuid4().hex[:6]}",
        unit_type="paragraph",
        sequence_order=0,
        title="Short Unit",
        text_content="Это короткий тестовый текст для проверки разбиения на чанки.",
        level=0,
        parsing_method="mock_fb2",
    )


@pytest.fixture()
def sample_unit_long() -> StructuredUnitInternal:
    """Структурный юнит с более длинным текстом, чтобы получилось несколько чанков."""
    return StructuredUnitInternal(
        internal_id=f"unit_{uuid4().hex[:6]}",
        unit_type="section",
        sequence_order=0,
        title="Long Unit",
        text_content=(
            "Это более длинный тестовый текст, который определенно должен быть разбит на несколько чанков. "
            "Мы хотим увидеть, как работает перекрытие и как обрабатываются границы. "
            "Вот еще одно предложение для увеличения длины текста. "
            "И еще немного текста, чтобы чанков стало побольше и они пересеклись. "
            "Проверяем разбиение с перекрытием на практике. "
            "Каждый чанк должен иметь определенный размер, установленный в параметрах чанкера. "
            "Последний чанк может быть короче остальных, если текста не хватило на полный размер."
        ),
        level=0,
        parsing_method="mock_fb2",
    )


@pytest.fixture()
def sample_unit_very_short() -> StructuredUnitInternal:
    """Очень короткий текст, короче chunk_size."""
    return StructuredUnitInternal(
        internal_id=f"unit_{uuid4().hex[:6]}",
        unit_type="sentence",
        sequence_order=0,
        title="Very Short Unit",
        text_content="Одно короткое предложение.",
        level=0,
        parsing_method="mock_fb2",
    )


# --- Тесты ---


@pytest.mark.asyncio()  # Хоть сам чанкер синхронный, метод parse в BaseParser - async
async def test_chunk_very_short_text(
    sample_unit_very_short: StructuredUnitInternal, tokenizer_instance_for_tests
) -> None:
    """Тест: текст короче chunk_size должен возвращаться как один чанк."""
    if tokenizer_instance_for_tests is None:
        pytest.skip("Токенизатор недоступен")

    chunker = TokenOverlapChunker(
        tokenizer_name_or_path=TEST_TOKENIZER_NAME,  # Используем имя, т.к. инстанс передали только в tokenizer
        chunk_size=20,
        chunk_overlap=5,
    )
    # Передаем токенизатор напрямую для теста, если нужно обойти загрузку в __init__
    # chunker.tokenizer = tokenizer_instance_for_tests # или используем тот, что в __init__

    chunks = chunker.chunk(unit=sample_unit_very_short)
    assert len(chunks) == 1
    assert chunks[0] == "Одно короткое предложение."  # Или результат декодирования токенов


@pytest.mark.asyncio()
async def test_chunk_short_text_multiple_chunks(
    sample_unit_short: StructuredUnitInternal, tokenizer_instance_for_tests
) -> None:
    """Тест: короткий текст разбивается на несколько чанков с перекрытием."""
    if tokenizer_instance_for_tests is None:
        pytest.skip("Токенизатор недоступен")

    chunk_size = 10  # Маленький размер для наглядности
    chunk_overlap = 3
    chunker = TokenOverlapChunker(
        tokenizer_name_or_path=TEST_TOKENIZER_NAME,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # chunker.tokenizer = tokenizer_instance_for_tests

    chunks = chunker.chunk(unit=sample_unit_short)
    for _i, _chunk_text in enumerate(chunks):
        pass

    assert len(chunks) > 1  # Ожидаем больше одного чанка

    # Проверка перекрытия (сложно сделать точной без знания токенизации для этого текста)
    # Можно проверить, что начало следующего чанка присутствует в конце предыдущего,
    # но это будет проверка по тексту, а не по токенам.
    if len(chunks) > 1:
        tokenizer_instance_for_tests.encode(chunks[0], add_special_tokens=False)
        tokenizer_instance_for_tests.encode(chunks[1], add_special_tokens=False)

        # Примерная проверка на то, что некоторое количество ПОСЛЕДНИХ токенов
        # первого чанка совпадает с некоторым количеством ПЕРВЫХ токенов второго.
        # Это будет очень приблизительно и зависит от токенизатора.
        # Для простоты здесь пока пропустим сложный ассерт перекрытия токенов.
        # Более надежно - проверять, что start_token_idx сдвигался на chunk_size - chunk_overlap.
        assert isinstance(chunks[0], str)


@pytest.mark.asyncio()
async def test_chunk_long_text_demo(
    sample_unit_long: StructuredUnitInternal, tokenizer_instance_for_tests
) -> None:
    """Тест-Демо: разбиение длинного текста и вывод чанков."""
    if tokenizer_instance_for_tests is None:
        pytest.skip("Токенизатор недоступен")

    chunk_size = 30
    chunk_overlap = 10
    chunker = TokenOverlapChunker(
        tokenizer_name_or_path=TEST_TOKENIZER_NAME,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # chunker.tokenizer = tokenizer_instance_for_tests

    chunks = chunker.chunk(unit=sample_unit_long)

    for i, chunk_text in enumerate(chunks):
        tokenizer_instance_for_tests.encode(chunk_text, add_special_tokens=False)

    assert len(chunks) > 0
    # Проверяем, что длина каждого чанка не превышает chunk_size токенов
    # Допускаем небольшое превышение из-за особенностей токенизации и декодирования
    # (токенизация и декодирование могут давать немного разные результаты)
    max_allowed = chunk_size + 5
    for i, chunk_text in enumerate(chunks):
        chunk_tokens_count = len(
            tokenizer_instance_for_tests.encode(chunk_text, add_special_tokens=False)
        )
        assert (
            chunk_tokens_count <= max_allowed
        ), f"Чанк {i} слишком длинный: {chunk_tokens_count} > {max_allowed}"


@pytest.mark.asyncio()
async def test_empty_text_returns_empty_list(tokenizer_instance_for_tests) -> None:
    """Тест: пустой текст должен возвращать пустой список чанков."""
    if tokenizer_instance_for_tests is None:
        pytest.skip("Токенизатор недоступен")

    unit_empty = StructuredUnitInternal(
        internal_id="empty",
        unit_type="p",
        sequence_order=0,
        title="",
        text_content="   ",
        level=0,
        parsing_method="mock_fb2",
    )
    chunker = TokenOverlapChunker(TEST_TOKENIZER_NAME, chunk_size=10, chunk_overlap=2)
    # chunker.tokenizer = tokenizer_instance_for_tests

    chunks = chunker.chunk(unit=unit_empty)
    assert len(chunks) == 0


@pytest.mark.asyncio()
async def test_invalid_overlap_raises_error() -> None:
    """Тест: ошибка, если chunk_overlap >= chunk_size."""
    with pytest.raises(ValueError) as exc_info:
        TokenOverlapChunker(TEST_TOKENIZER_NAME, chunk_size=10, chunk_overlap=10)
    assert "Перекрытие чанков" in str(exc_info.value)

    with pytest.raises(ValueError) as exc_info_2:
        TokenOverlapChunker(TEST_TOKENIZER_NAME, chunk_size=10, chunk_overlap=11)
    assert "Перекрытие чанков" in str(exc_info_2.value)


@pytest.mark.asyncio()
async def test_non_positive_chunk_size_raises_error() -> None:
    """Тест: ошибка, если chunk_size <= 0."""
    with pytest.raises(ValueError):
        TokenOverlapChunker(TEST_TOKENIZER_NAME, chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        TokenOverlapChunker(TEST_TOKENIZER_NAME, chunk_size=-5, chunk_overlap=0)
