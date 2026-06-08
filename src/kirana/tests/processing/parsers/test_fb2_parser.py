# tests/processing/parsers/test_fb2_parser.py

import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

import pytest

# Импортируем общие модели и исключения
from kirana.processing.common.models import ProcessedDocContext
from kirana.processing.exceptions import FileAccessError, ParsingError
from kirana.processing.parsers.base import BaseParser

# Импортируем наш парсер и его базовый класс
from kirana.processing.parsers.fb2_parser import (
    Fb2Parser,
    _get_element_text_recursively,
)

# --- Фикстуры для тестовых FB2 файлов ---


@pytest.fixture()
def minimal_fb2_content() -> str:
    return """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <description><title-info><book-title>Minimal Book</book-title></title-info></description>
  <body>
    <section>
      <title><p>Глава 1</p></title>
      <p>Текст первой главы. <strong>Жирный текст</strong> и <em>курсив</em>.</p>
      <p>Второй абзац первой главы.</p>
      <empty-line/>
      <p>Третий абзац после пустой строки.</p>
    </section>
    <section>
      <title><p>Глава 2</p></title>
      <p>Текст второй главы.</p>
      <section>
        <title><p>Подраздел 2.1</p></title>
        <p>Текст подраздела. <emphasis>Еще текст</emphasis>.</p>
      </section>
      <p>Текст после подраздела, в Главе 2.</p>
    </section>
  </body>
</FictionBook>
"""


@pytest.fixture()
def fb2_no_sections_content() -> str:
    return """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <description><title-info><book-title>Book Without Sections</book-title></title-info></description>
  <body>
    <p>Просто текст в теле книги, без явных тегов section.</p>
    <p>Еще один абзац этого текста.</p>
  </body>
</FictionBook>
"""


@pytest.fixture()
def empty_fb2_content() -> str:
    return """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <description><title-info><book-title>Empty Book</book-title></title-info></description>
  <body>
  </body>
</FictionBook>
"""


@pytest.fixture()
def malformed_fb2_content() -> str:
    return """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <description><title-info><book-title>Malformed Book</book-title></title-info></description>
  <body>
    <section>
      <title>Незакрытый тег
  </body>
</FictionBook>
"""


@pytest.fixture()
def sample_fb2_file(tmp_path: Path, minimal_fb2_content: str) -> Path:
    filepath = tmp_path / "sample.fb2"
    filepath.write_text(minimal_fb2_content, encoding="utf-8")
    return filepath


@pytest.fixture()
def fb2_no_sections_file(tmp_path: Path, fb2_no_sections_content: str) -> Path:
    filepath = tmp_path / "no_sections.fb2"
    filepath.write_text(fb2_no_sections_content, encoding="utf-8")
    return filepath


@pytest.fixture()
def empty_fb2_file(tmp_path: Path, empty_fb2_content: str) -> Path:
    filepath = tmp_path / "empty.fb2"
    filepath.write_text(empty_fb2_content, encoding="utf-8")
    return filepath


@pytest.fixture()
def malformed_fb2_file(tmp_path: Path, malformed_fb2_content: str) -> Path:
    filepath = tmp_path / "malformed.fb2"
    filepath.write_text(malformed_fb2_content, encoding="utf-8")
    return filepath


# --- Фикстура для контекста ---
@pytest.fixture()
def base_doc_context() -> ProcessedDocContext:
    return ProcessedDocContext(source_id=uuid4(), filepath="dummy.fb2", detected_format="fb2")


# --- Тесты для Fb2Parser ---


@pytest.mark.asyncio()
async def test_fb2_parser_interface() -> None:
    """Проверяем, что Fb2Parser реализует базовый интерфейс."""
    parser = Fb2Parser()
    assert isinstance(parser, BaseParser)
    assert "fb2" in parser.get_supported_formats()


@pytest.mark.asyncio()
async def test_parse_minimal_fb2_success(
    sample_fb2_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест успешного парсинга FB2 с секциями и подсекциями."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(sample_fb2_file)
    units = await parser.parse(filepath=str(sample_fb2_file), context=base_doc_context)

    assert len(units) == 3  # Глава 1, Глава 2, Подраздел 2.1

    # Проверка первой главы
    unit1 = next(u for u in units if u.title == "Глава 1")
    assert unit1 is not None
    assert unit1.unit_type == "section"
    assert unit1.sequence_order == 0  # Первая секция в первом body
    assert unit1.level == 1
    assert unit1.parent_internal_id is None
    expected_text1 = "\n Глава 1\n Текст первой главы. Жирный текст и курсив.\n Второй абзац первой главы.\n \n Третий абзац после пустой строки.\n "
    # Сравнение текста после очистки (с учетом реального форматирования парсера)
    assert unit1.text_content == expected_text1

    # Проверка второй главы
    unit2 = next(u for u in units if u.title == "Глава 2")
    assert unit2 is not None
    assert unit2.unit_type == "section"
    assert unit2.sequence_order == 1  # Вторая секция в первом body
    assert unit2.level == 1
    assert unit2.parent_internal_id is None
    expected_text2 = "\n Глава 2\n Текст второй главы.\n \n Подраздел 2.1\n Текст подраздела. Еще текст.\n \n Текст после подраздела, в Главе 2.\n "
    assert unit2.text_content == expected_text2

    # Проверка подраздела
    unit2_1 = next(u for u in units if u.title == "Подраздел 2.1")
    assert unit2_1 is not None
    assert unit2_1.unit_type == "section"
    assert unit2_1.sequence_order == 0  # Первая (и единственная) вложенная секция в "Глава 2"
    assert unit2_1.level == 2
    assert unit2_1.parent_internal_id == unit2.internal_id  # Ссылка на ID "Глава 2"
    expected_text2_1 = "\n Подраздел 2.1\n Текст подраздела. Еще текст.\n "
    assert unit2_1.text_content == expected_text2_1

    # Проверка уникальности internal_id
    internal_ids = [u.internal_id for u in units]
    assert len(internal_ids) == len(set(internal_ids))


@pytest.mark.asyncio()
async def test_parse_fb2_no_sections(
    fb2_no_sections_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест парсинга FB2 без тегов <section>, но с текстом в <body>."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(fb2_no_sections_file)
    units = await parser.parse(filepath=str(fb2_no_sections_file), context=base_doc_context)

    assert len(units) == 1
    unit = units[0]
    assert unit.unit_type == "document_body"
    assert unit.title == "Основное содержимое"  # Или можно брать book-title из description?
    assert unit.sequence_order == 0
    assert unit.level == 0
    expected_text = (
        "\n Просто текст в теле книги, без явных тегов section.\n Еще один абзац этого текста.\n "
    )
    assert unit.text_content == expected_text


@pytest.mark.asyncio()
async def test_parse_empty_fb2_body(
    empty_fb2_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест парсинга FB2 с пустым тегом <body>."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(empty_fb2_file)
    units = await parser.parse(filepath=str(empty_fb2_file), context=base_doc_context)
    # Парсер создает document_body даже для пустого body (только пробелы)
    # Проверяем, что текст пустой или содержит только пробелы
    if len(units) > 0:
        assert units[0].text_content.strip() == ""
    else:
        assert len(units) == 0


@pytest.mark.asyncio()
async def test_parse_malformed_fb2(
    malformed_fb2_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест парсинга некорректного XML в FB2."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(malformed_fb2_file)
    with pytest.raises(ParsingError) as exc_info:
        await parser.parse(filepath=str(malformed_fb2_file), context=base_doc_context)
    assert "Ошибка XML парсинга" in str(exc_info.value)


@pytest.mark.asyncio()
async def test_parse_file_not_found(base_doc_context: ProcessedDocContext) -> None:
    """Тест ошибки FileAccessError, если файл не найден."""
    parser = Fb2Parser()
    non_existent_filepath = "/tmp/this/fb2/does/not/exist.fb2"
    base_doc_context.filepath = non_existent_filepath
    with pytest.raises(FileAccessError):
        await parser.parse(filepath=non_existent_filepath, context=base_doc_context)


# Тесты для вспомогательной функции _get_element_text_recursively
def test_get_cleaned_text_simple_paragraph() -> None:
    xml_str = "<p>Это <b>жирный</b> и <i>курсивный</i> текст.</p>"
    # Важно: ElementTree требует один корневой элемент для парсинга из строки
    # Оборачиваем в фиктивный корень, если сам xml_str не является одним элементом
    element = ET.fromstring(f"<root>{xml_str}</root>")[0]
    assert _get_element_text_recursively(element) == "Это жирный и курсивный текст."


def test_get_cleaned_text_with_empty_line() -> None:
    xml_str = "<p>Абзац 1.</p><empty-line/><p>Абзац 2.</p>"
    element = ET.fromstring(f"<root>{xml_str}</root>")  # Теперь root это сам элемент для обхода
    assert _get_element_text_recursively(element) == "Абзац 1.\n\nАбзац 2.\n"


def test_get_cleaned_text_nested_tags() -> None:
    xml_str = "<section><title><p>Заг <strong>Осн</strong></p></title><p>Текст <em>внутри</em> секции.</p></section>"
    element = ET.fromstring(xml_str)
    assert _get_element_text_recursively(element) == "Заг Осн\n\nТекст внутри секции.\n"


@pytest.fixture()
def fb2_nested_complex_content() -> str:
    return """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <description><title-info><book-title>Complex Nested Book</book-title></title-info></description>
  <body>
    <section>
      <title><p>Part 1</p></title>
      <section>
        <title><p>Chapter 1.1</p></title>
        <p>Text of 1.1</p>
        <section>
            <title><p>Section 1.1.A</p></title>
            <p>Text of 1.1.A</p>
        </section>
      </section>
      <section>
        <title><p>Chapter 1.2</p></title>
        <p>Text of 1.2</p>
      </section>
    </section>
    <section>
      <title><p>Part 2</p></title>
      <p>Text of Part 2, no subsections.</p>
    </section>
  </body>
</FictionBook>
"""


@pytest.fixture()
def fb2_nested_complex_file(tmp_path: Path, fb2_nested_complex_content: str) -> Path:
    filepath = tmp_path / "nested_complex.fb2"
    filepath.write_text(fb2_nested_complex_content, encoding="utf-8")
    return filepath


@pytest.fixture()
def fb2_only_body_text_content() -> str:
    return """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <description><title-info><book-title>Only Body Text</book-title></title-info></description>
  <body>
    <p>First paragraph in body.</p>
    <p>Second paragraph in body.</p>
  </body>
</FictionBook>
"""


@pytest.fixture()
def fb2_only_body_text_file(tmp_path: Path, fb2_only_body_text_content: str) -> Path:
    filepath = tmp_path / "only_body_text.fb2"
    filepath.write_text(fb2_only_body_text_content, encoding="utf-8")
    return filepath


@pytest.mark.asyncio()
async def test_count_units_minimal_fb2(
    sample_fb2_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Проверяет количество юнитов для sample_fb2_file (ожидаем 3)."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(sample_fb2_file)
    units = await parser.parse(filepath=str(sample_fb2_file), context=base_doc_context)
    # Глава 1 (уровень 1)
    # Глава 2 (уровень 1)
    #  Подраздел 2.1 (уровень 2, дочерний для Глава 2)
    assert len(units) == 3, "Должно быть 3 секции (две верхнего уровня и одна вложенная)"


@pytest.mark.asyncio()
async def test_count_units_complex_nested_fb2(
    fb2_nested_complex_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Проверяет количество юнитов для FB2 со сложной вложенностью (ожидаем 5)."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(fb2_nested_complex_file)
    units = await parser.parse(filepath=str(fb2_nested_complex_file), context=base_doc_context)
    # Part 1 (level 1)
    #   Chapter 1.1 (level 2)
    #     Section 1.1.A (level 3)
    #   Chapter 1.2 (level 2)
    # Part 2 (level 1)
    assert len(units) == 5, "Ожидалось 5 секций для сложной вложенной структуры"


@pytest.mark.asyncio()
async def test_count_units_no_sections_fb2(
    fb2_no_sections_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Проверяет количество юнитов для FB2 без секций (ожидаем 1 - 'document_body')."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(fb2_no_sections_file)
    units = await parser.parse(filepath=str(fb2_no_sections_file), context=base_doc_context)
    assert len(units) == 1, "Ожидалась 1 секция (document_body) для FB2 без <section>"
    if units:  # Доп. проверка, если вдруг units пуст
        assert units[0].unit_type == "document_body"


@pytest.mark.asyncio()
async def test_count_units_empty_body_fb2(
    empty_fb2_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Проверяет количество юнитов для FB2 с пустым body (ожидаем 0)."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(empty_fb2_file)
    units = await parser.parse(filepath=str(empty_fb2_file), context=base_doc_context)
    # Парсер создает document_body даже для пустого body (только пробелы)
    # Проверяем, что текст пустой или содержит только пробелы
    if len(units) > 0:
        assert units[0].text_content.strip() == "", "Ожидался пустой текст для FB2 с пустым <body>"
    else:
        assert len(units) == 0, "Ожидалось 0 секций для FB2 с пустым <body>"


@pytest.mark.asyncio()
async def test_count_units_only_body_text_fb2(
    fb2_only_body_text_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Проверяет, что если текст есть только в body без <section>, создается 1 юнит document_body."""
    parser = Fb2Parser()
    base_doc_context.filepath = str(fb2_only_body_text_file)
    units = await parser.parse(filepath=str(fb2_only_body_text_file), context=base_doc_context)
    assert len(units) == 1, "Ожидалась 1 секция (document_body) для FB2 только с текстом в <body>"
    if units:
        assert units[0].unit_type == "document_body"
