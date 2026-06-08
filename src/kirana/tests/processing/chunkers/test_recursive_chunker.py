# tests/processing/chunkers/test_recursive_chunker.py

import pytest
import tiktoken
from pydantic import ValidationError

# Импортируем наш чанкер
from kirana.processing.chunkers.recursive_chunker import (
    DEFAULT_SEPARATORS,
    RecursiveCharacterTextSplitter,
)

# Импортируем модели и исключения
from kirana.processing.common.models import StructuredUnitInternal

# Для передачи в chunk

# --- Фикстуры ---


@pytest.fixture(scope="session")
def tokenizer() -> tiktoken.Encoding:
    """Предоставляет экземпляр токенизатора cl100k_base."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as e:
        pytest.skip(
            f"Не удалось загрузить tiktoken кодировку 'cl100k_base', тесты будут пропущены: {e}"
        )


@pytest.fixture()
def sample_unit_short() -> StructuredUnitInternal:
    """Короткий юнит, меньше chunk_size."""
    return StructuredUnitInternal(
        unit_type="test_section",
        sequence_order=0,
        title="Short Unit",
        level=1,
        text_content="Это короткий текст для тестирования чанкера. Меньше ста токенов.",
        parsing_method="test",
    )


@pytest.fixture()
def sample_unit_long(tokenizer: tiktoken.Encoding) -> StructuredUnitInternal:
    """Длинный юнит, который точно потребует разбиения."""
    base_sentence = "Это предложение повторяется много раз, чтобы создать длинный текст. "
    # Посчитаем токены в предложении
    tokens_per_sentence = len(tokenizer.encode(base_sentence))
    # Хотим примерно 1500 токенов, chunk_size будет 1000
    repetitions = (1500 // tokens_per_sentence) + 1
    long_text = (base_sentence * repetitions).strip()
    return StructuredUnitInternal(
        unit_type="test_section_long",
        sequence_order=0,
        title="Long Unit",
        level=1,
        text_content=long_text,
        parsing_method="test",
    )


@pytest.fixture()
def sample_unit_with_separators() -> StructuredUnitInternal:
    """Юнит с разными сепараторами."""
    text = (
        "Первый параграф.\n\n"
        "Второй параграф. У него есть несколько предложений. Например, это.\n"
        "И это тоже предложение.\n\n"
        "Третий параграф с короткими предложениями. Одно. Два. Три.\n"
        "Просто слова слова слова слова слова слова."
    )
    return StructuredUnitInternal(
        unit_type="test_sep_section",
        sequence_order=0,
        title="Unit with Separators",
        level=1,
        text_content=text,
        parsing_method="test",
    )


# --- Тесты инициализации ---


def test_recursive_chunker_init_default(tokenizer: tiktoken.Encoding) -> None:
    """Тест инициализации с дефолтными параметрами."""
    chunker = RecursiveCharacterTextSplitter(tokenizer=tokenizer)
    assert chunker._chunk_size == 1000
    assert chunker._chunk_overlap == 200
    assert chunker._separators == DEFAULT_SEPARATORS
    assert chunker._keep_separator is True
    assert chunker._tokenizer is tokenizer


def test_recursive_chunker_init_custom(tokenizer: tiktoken.Encoding) -> None:
    """Тест инициализации с кастомными параметрами."""
    separators = ["\n", " "]
    chunker = RecursiveCharacterTextSplitter(
        separators=separators,
        keep_separator=False,
        chunk_size=50,
        chunk_overlap=10,
        tokenizer=tokenizer,
    )
    assert chunker._chunk_size == 50
    assert chunker._chunk_overlap == 10
    assert chunker._separators == separators
    assert chunker._keep_separator is False


def test_recursive_chunker_init_invalid_overlap(tokenizer: tiktoken.Encoding) -> None:
    """Тест ошибки при невалидном chunk_overlap."""
    with pytest.raises(
        ValidationError, match=".*Перекрытие чанков.*не может быть больше или равно.*"
    ):
        RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=100, tokenizer=tokenizer)
    with pytest.raises(ValidationError, match=".*Input should be greater than or equal to 0.*"):
        RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=-10, tokenizer=tokenizer)


def test_recursive_chunker_init_invalid_chunk_size(tokenizer: tiktoken.Encoding) -> None:
    """Тест ошибки при невалидном chunk_size."""
    with pytest.raises(ValidationError, match=".*Input should be greater than 0.*"):
        RecursiveCharacterTextSplitter(chunk_size=0, tokenizer=tokenizer)


# --- Тесты основного метода chunk ---


@pytest.mark.asyncio()  # Хотя сам chunk не async, тест будет таким для унификации
async def test_chunk_short_text(
    sample_unit_short: StructuredUnitInternal, tokenizer: tiktoken.Encoding
) -> None:
    """Тест: короткий текст (меньше chunk_size) возвращается как один чанк."""
    chunker = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0, tokenizer=tokenizer)
    chunks = chunker.chunk(unit=sample_unit_short)

    assert len(chunks) == 1
    assert chunks[0] == sample_unit_short.text_content
    assert chunker._length_function(chunks[0]) <= chunker._chunk_size


@pytest.mark.asyncio()
async def test_chunk_long_text_no_overlap(
    sample_unit_long: StructuredUnitInternal, tokenizer: tiktoken.Encoding
) -> None:
    """Тест: длинный текст разбивается на несколько чанков без перекрытия."""
    chunk_size = 100  # Маленький размер для наглядности
    chunker = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=0, tokenizer=tokenizer
    )
    chunks = chunker.chunk(unit=sample_unit_long)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.strip() != ""  # Нет пустых чанков
        assert chunker._length_function(chunk) <= chunk_size
    # Проверим, что весь текст присутствует (с учетом возможных изменений при join/decode)
    reconstructed_text_simple_join = "".join(chunks)
    original_text_no_spaces = sample_unit_long.text_content.replace(" ", "")
    reconstructed_text_no_spaces = reconstructed_text_simple_join.replace(" ", "")
    # Сравнение без пробелов, т.к. join мог их добавить/убрать между токенами/словами
    # Этот assert очень приблизительный.
    assert len(reconstructed_text_no_spaces) >= len(original_text_no_spaces) * 0.95


@pytest.mark.asyncio()
async def test_chunk_long_text_with_overlap(
    sample_unit_long: StructuredUnitInternal, tokenizer: tiktoken.Encoding
) -> None:
    """Тест: длинный текст разбивается на чанки с перекрытием."""
    chunk_size = 150
    chunk_overlap = 30  # в токенах
    chunker = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, tokenizer=tokenizer
    )
    chunks = chunker.chunk(unit=sample_unit_long)

    assert len(chunks) > 1
    previous_chunk_tokens = None
    for i, chunk_text in enumerate(chunks):
        assert chunk_text.strip() != ""
        current_chunk_tokens = tokenizer.encode(chunk_text)
        assert len(current_chunk_tokens) <= chunk_size

        if i > 0 and previous_chunk_tokens:
            # Проверяем перекрытие
            # Последние N токенов предыдущего чанка должны быть началом текущего
            # Это сложная проверка, т.к. декодирование среза токенов не всегда дает идентичный текст
            # Сравним по токенам, если возможно
            expected_overlap_tokens = previous_chunk_tokens[-chunk_overlap:]
            current_prefix_tokens = current_chunk_tokens[
                :chunk_overlap
            ]  # или min(chunk_overlap, len(current_chunk_tokens))

            # Для упрощения, пока проверим, что начало текущего (декодированное)
            # примерно соответствует концу предыдущего (декодированному)
            # Это очень грубая проверка.
            tokenizer.decode(expected_overlap_tokens)
            tokenizer.decode(current_prefix_tokens)

            # Для точного совпадения лучше сравнивать именно токены, а не текст
            # (из-за возможных артефактов decode на границах)
            # Но если перекрытие работает правильно, токены должны совпадать.
            if len(expected_overlap_tokens) == len(
                current_prefix_tokens
            ):  # Если есть что сравнивать
                assert (
                    current_prefix_tokens == expected_overlap_tokens
                ), f"Ошибка перекрытия на чанке {i}. Ожидался префикс токенов: {expected_overlap_tokens}, получили: {current_prefix_tokens}"
            else:
                pass

        previous_chunk_tokens = current_chunk_tokens


@pytest.mark.asyncio()
async def test_chunk_with_separators_and_keep(
    sample_unit_with_separators: StructuredUnitInternal, tokenizer: tiktoken.Encoding
) -> None:
    """Тест чанкинга текста с разными сепараторами и их сохранением."""
    chunk_size = 30  # Маленький для проверки сохранения сепараторов
    chunker = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=5,
        tokenizer=tokenizer,
        separators=["\n\n", "\n", ". "],
        keep_separator=True,
    )
    chunks = chunker.chunk(unit=sample_unit_with_separators)

    assert len(chunks) > 0
    text_joined = "".join(
        chunks
    )  # При keep_separator=True, join без доп. символов должен давать близкий к исходному

    # Проверим, что сепараторы в основном сохранились
    assert "\n\n" in text_joined
    assert sample_unit_with_separators.text_content.startswith(chunks[0])
    for chunk in chunks:
        assert chunker._length_function(chunk) <= chunk_size


@pytest.mark.asyncio()
async def test_chunk_with_separators_no_keep(
    sample_unit_with_separators: StructuredUnitInternal, tokenizer: tiktoken.Encoding
) -> None:
    """Тест чанкинга текста с сепараторами, но без их сохранения."""
    chunk_size = 20
    chunker = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=3,
        tokenizer=tokenizer,
        separators=[
            "\n\n",
            "\n",
            ". ",
        ],  # Не берем пробел, чтобы не получить слишком много чанков
        keep_separator=False,
    )
    chunks = chunker.chunk(unit=sample_unit_with_separators)

    assert len(chunks) > 0
    for chunk in chunks:
        assert chunker._length_function(chunk) <= chunk_size
        assert "\n\n" not in chunk  # Сепараторы должны быть удалены
        assert ".\n" not in chunk  # Сепараторы должны быть удалены
        # Если ". " был сепаратором, то точка и пробел должны быть удалены


@pytest.mark.asyncio()
async def test_chunk_empty_unit_text(tokenizer: tiktoken.Encoding) -> None:
    """Тест: пустой текст юнита возвращает пустой список чанков."""
    empty_unit = StructuredUnitInternal(
        unit_type="empty",
        sequence_order=0,
        title="Empty",
        text_content="   ",
        level=0,
        parsing_method="test",
    )
    chunker = RecursiveCharacterTextSplitter(tokenizer=tokenizer)
    chunks = chunker.chunk(unit=empty_unit)
    assert chunks == []

    empty_unit_none = StructuredUnitInternal(
        unit_type="empty",
        sequence_order=0,
        title="Empty None",
        text_content="",
        level=0,
        parsing_method="test",
    )  # type: ignore
    chunks_none = chunker.chunk(unit=empty_unit_none)
    assert chunks_none == []
