# tests/processing/steps/test_preprocessing_step.py

from pathlib import Path
from uuid import uuid4

import pytest

# Импортируем модели и исключения
from kirana.processing.common.models import ProcessedDocContext
from kirana.processing.exceptions import (
    FileAccessError,
    MetadataExtractionError,
)

# Импортируем тестируемую функцию
from kirana.processing.steps.preprocessing_step import preprocess_file

# --- Фикстуры для тестовых файлов ---


@pytest.fixture()
def sample_fb2_file(tmp_path: Path) -> Path:
    """Создает простой временный FB2 файл для теста."""
    filepath = tmp_path / "test_book.fb2"
    content = """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0" xmlns:l="http://www.w3.org/1999/xlink">
  <description>
    <title-info>
      <genre>sf_fantasy</genre>
      <author>
        <first-name>Иван</first-name>
        <last-name>Петров</last-name>
      </author>
      <book-title>Приключения Тестового Героя</book-title>
      <lang>ru</lang>
      <sequence name="Хроники Кираны" number="1"/>
    </title-info>
    <document-info>
        <author><nickname>Test Creator</nickname></author>
        <date>2023-01-01</date>
        <version>1.0</version>
    </document-info>
  </description>
  <body>
    <section><title><p>Глава 1</p></title><p>Текст главы...</p></section>
  </body>
</FictionBook>
    """
    filepath.write_text(content, encoding="utf-8")
    return filepath


@pytest.fixture()
def sample_pdf_file(tmp_path: Path) -> Path:
    """Создает пустой PDF файл (реальное содержимое не важно для заглушки извлечения метаданных)."""
    filepath = tmp_path / "test_document.pdf"
    # Для простоты просто создаем пустой файл, т.к. наш _extract_metadata_pdf пока заглушка
    # Для реального PDF можно было бы взять маленький легальный PDF из сети.
    filepath.write_bytes(b"%PDF-1.4\n%EOF")  # Минимально валидный "пустой" PDF
    return filepath


@pytest.fixture()
def sample_txt_file(tmp_path: Path) -> Path:
    """Создает простой TXT файл."""
    filepath = tmp_path / "test_notes.txt"
    filepath.write_text("Просто текстовый файл.\nБез особых метаданных.", encoding="utf-8")
    return filepath


@pytest.fixture()
def file_no_extension(tmp_path: Path) -> Path:
    """Создает файл без расширения."""
    filepath = tmp_path / "filewithoutextension"
    filepath.write_text("Некий контент.")
    return filepath


@pytest.fixture()
def unknown_extension_file(tmp_path: Path) -> Path:
    """Создает файл с неизвестным расширением."""
    filepath = tmp_path / "document.unknownext"
    filepath.write_text("Content of unknown type.")
    return filepath


# --- Фикстура для ProcessedDocContext ---
@pytest.fixture()
def base_doc_context() -> ProcessedDocContext:
    """Создает базовый ProcessedDocContext."""
    return ProcessedDocContext(
        source_id=uuid4(), filepath="dummy.txt"
    )  # filepath будет перезаписан


# --- Тесты ---


@pytest.mark.asyncio()
async def test_preprocess_fb2_success(
    sample_fb2_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест успешной предобработки FB2 файла."""
    base_doc_context.filepath = str(sample_fb2_file)

    await preprocess_file(context=base_doc_context)

    assert base_doc_context.detected_format == "fb2"
    assert base_doc_context.extracted_metadata is not None
    meta = base_doc_context.extracted_metadata
    assert meta.title == "Приключения Тестового Героя"
    assert "Петров Иван" in meta.authors or "Иван Петров" in meta.authors
    assert meta.language == "ru"
    assert meta.series_title == "Хроники Кираны"
    assert meta.series_number == 1
    assert base_doc_context.language == "ru"  # Язык должен установиться из метаданных


@pytest.mark.asyncio()
async def test_preprocess_pdf_stub(
    sample_pdf_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест предобработки PDF файла (с текущей заглушкой для метаданных)."""
    base_doc_context.filepath = str(sample_pdf_file)

    await preprocess_file(context=base_doc_context)

    assert base_doc_context.detected_format == "pdf"
    assert base_doc_context.extracted_metadata is not None
    assert (
        "PDF metadata extraction not fully implemented"
        in base_doc_context.extracted_metadata.raw.get("note", "")
    )
    # Язык не должен быть установлен из заглушки (если там его нет)
    # Пока не реализован детектор, context.language останется None или дефолтным
    # Для этого теста пока ожидаем None, если он не установлен детектором (которого нет)
    # Это изменится, когда добавим детектор языка или если заглушка PDF вернет язык.
    assert base_doc_context.language is None  # Или дефолтный язык из конфига, если есть


@pytest.mark.asyncio()
async def test_preprocess_txt_success(
    sample_txt_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест предобработки TXT файла."""
    base_doc_context.filepath = str(sample_txt_file)

    await preprocess_file(context=base_doc_context)

    assert base_doc_context.detected_format == "txt"
    assert base_doc_context.extracted_metadata is not None
    assert (
        not base_doc_context.extracted_metadata.title
    )  # TXT обычно не имеет заголовка в метаданных
    assert not base_doc_context.extracted_metadata.authors
    # Язык также должен будет определяться детектором, если TXT не содержит его
    assert base_doc_context.language is None  # Ожидаем None пока нет детектора


@pytest.mark.asyncio()
async def test_preprocess_file_not_found(base_doc_context: ProcessedDocContext) -> None:
    """Тест ошибки FileAccessError, если файл не найден."""
    base_doc_context.filepath = "/tmp/this/file/is/surely/nonexistent.doc"

    with pytest.raises(FileAccessError) as exc_info:
        await preprocess_file(context=base_doc_context)
    assert base_doc_context.filepath in str(exc_info.value)


@pytest.mark.asyncio()
async def test_preprocess_file_no_extension(
    file_no_extension: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест: файл без расширения обрабатывается через детекцию по сигнатуре."""
    base_doc_context.filepath = str(file_no_extension)

    await preprocess_file(context=base_doc_context)
    assert base_doc_context.detected_format == "txt"
    assert base_doc_context.extracted_metadata is not None


@pytest.mark.asyncio()
async def test_preprocess_unknown_extension(
    unknown_extension_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест: файл с неизвестным расширением обрабатывается (без ошибки, но без специфических метаданных)."""
    base_doc_context.filepath = str(unknown_extension_file)

    await preprocess_file(context=base_doc_context)

    assert base_doc_context.detected_format == "unknownext"
    assert base_doc_context.extracted_metadata is not None
    # Ожидаем, что title и authors будут None, т.к. специфического обработчика нет
    assert base_doc_context.extracted_metadata.title is None
    assert not base_doc_context.extracted_metadata.authors
    # Язык также будет None без детектора
    assert base_doc_context.language is None
    assert base_doc_context.extracted_metadata.raw.get("detected_format") == "unknownext"


@pytest.mark.asyncio()
async def test_preprocess_fb2_parsing_error(
    tmp_path: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест MetadataExtractionError при парсинге битого FB2."""
    filepath = tmp_path / "broken.fb2"
    filepath.write_text("<?xml version='1.0'?><FictionBook><unclosedtag>", encoding="utf-8")
    base_doc_context.filepath = str(filepath)

    with pytest.raises(MetadataExtractionError) as exc_info:
        await preprocess_file(context=base_doc_context)
    assert "XML parsing error" in str(exc_info.value)  # Проверяем часть сообщения
