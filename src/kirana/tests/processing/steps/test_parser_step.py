# tests/processing/steps/test_parsing_step.py

from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

# Импортируем модели, исключения, и базовый парсер
from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
)
from kirana.processing.exceptions import (
    ParsingError,
    ProcessingError,
    UnsupportedFormatError,
)

# Импортируем тестируемую функцию
from kirana.processing.steps.parsing_step import parse_document_structure


# Фикстура для базового контекста
@pytest.fixture()
def base_doc_context() -> ProcessedDocContext:
    return ProcessedDocContext(
        source_id=uuid4(),
        filepath="/tmp/dummy_file.txt",  # Будет перезаписан в тестах
        detected_format=None,
    )


# Фикстуры для тестовых файлов (можно переиспользовать из test_fb2_parser.py, но лучше свои для изоляции)
@pytest.fixture()
def fb2_for_step_file(tmp_path: Path) -> Path:
    filepath = tmp_path / "test_for_step.fb2"
    content = """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <description><title-info><book-title>Step Test Book</book-title></title-info></description>
  <body><section><title><p>Глава Step</p></title><p>Текст главы.</p></section></body>
</FictionBook>"""
    filepath.write_text(content, encoding="utf-8")
    return filepath


@pytest.fixture()
def pdf_for_step_file(tmp_path: Path) -> Path:
    filepath = tmp_path / "test_for_step.pdf"
    filepath.write_text("%PDF-1.4 fake content")  # Содержимое не важно для заглушки
    return filepath


@pytest.fixture()
def txt_for_step_file(tmp_path: Path) -> Path:
    filepath = tmp_path / "test_for_step.txt"
    filepath.write_text("Simple text content for step test.")
    return filepath


# --- Тесты ---


@pytest.mark.asyncio()
async def test_parse_document_selects_fb2_parser(
    fb2_for_step_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест: parse_document_structure корректно выбирает и вызывает Fb2Parser."""
    base_doc_context.filepath = str(fb2_for_step_file)
    base_doc_context.detected_format = "fb2"

    # Мокаем метод parse у Fb2Parser, чтобы не выполнять реальный парсинг
    # а только проверить, что он был вызван
    mock_fb2_units = [
        StructuredUnitInternal(
            unit_type="mocked_fb2",
            sequence_order=0,
            title="Mocked",
            text_content="mocked",
            level=0,
            parsing_method="mock_fb2",
        )
    ]
    with patch(
        "kirana.processing.parsers.fb2_parser.Fb2Parser.parse",  # Полный путь к методу
        new_callable=AsyncMock,
        return_value=mock_fb2_units,
    ) as mocked_fb2_parse:
        result_units = await parse_document_structure(context=base_doc_context)

    mocked_fb2_parse.assert_called_once_with(
        filepath=str(fb2_for_step_file), context=base_doc_context
    )
    assert result_units == mock_fb2_units


@pytest.mark.asyncio()
async def test_parse_document_selects_dummy_pdf_parser(
    pdf_for_step_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест: parse_document_structure корректно выбирает и вызывает DummyPdfParser."""
    base_doc_context.filepath = str(pdf_for_step_file)
    base_doc_context.detected_format = "pdf"

    # DummyPdfParser уже прост, но для консистентности можно мокнуть его parse
    with patch(
        "kirana.processing.steps.parsing_step.DummyPdfParser.parse",  # Путь к методу в реестре
        new_callable=AsyncMock,
        return_value=[
            StructuredUnitInternal(
                unit_type="mocked_pdf",
                sequence_order=0,
                title="Mocked PDF",
                text_content="pdf",
                level=0,
                parsing_method="dummy_pdf",
            )
        ],
    ) as mocked_pdf_parse:
        result_units = await parse_document_structure(context=base_doc_context)

    mocked_pdf_parse.assert_called_once_with(
        filepath=str(pdf_for_step_file), context=base_doc_context
    )
    assert len(result_units) == 1
    assert result_units[0].unit_type == "mocked_pdf"


@pytest.mark.asyncio()
async def test_parse_document_unsupported_format(base_doc_context: ProcessedDocContext) -> None:
    """Тест: ошибка UnsupportedFormatError для неизвестного формата."""
    base_doc_context.filepath = "/tmp/file.unknown"
    base_doc_context.detected_format = "unknown"

    with pytest.raises(UnsupportedFormatError) as exc_info:
        await parse_document_structure(context=base_doc_context)
    assert "Unsupported file format: unknown" in str(exc_info.value)


@pytest.mark.asyncio()
async def test_parse_document_format_not_detected(
    base_doc_context: ProcessedDocContext,
) -> None:
    """Тест: ошибка UnsupportedFormatError, если формат не определен в контексте."""
    base_doc_context.filepath = "/tmp/file.nodetect"
    base_doc_context.detected_format = None  # Имитируем неопределенный формат

    with pytest.raises(UnsupportedFormatError) as exc_info:
        await parse_document_structure(context=base_doc_context)
    assert "Unsupported file format" in str(exc_info.value) or "Формат файла не определен" in str(
        exc_info.value
    )


@pytest.mark.asyncio()
async def test_parse_document_no_filepath_in_context(
    base_doc_context: ProcessedDocContext,
) -> None:
    """Тест: ошибка ProcessingError, если в контексте нет filepath."""
    base_doc_context.filepath = ""  # Имитируем пустой filepath
    base_doc_context.detected_format = "txt"  # Формат есть, но пути нет

    with pytest.raises(ProcessingError) as exc_info:
        await parse_document_structure(context=base_doc_context)
    assert "В контексте отсутствует путь к файлу" in str(exc_info.value)


@pytest.mark.asyncio()
async def test_parse_document_parser_raises_parsing_error(
    fb2_for_step_file: Path, base_doc_context: ProcessedDocContext
) -> None:
    """Тест: проброс ParsingError от конкретного парсера."""
    base_doc_context.filepath = str(fb2_for_step_file)
    base_doc_context.detected_format = "fb2"

    with (
        patch(
            "kirana.processing.parsers.fb2_parser.Fb2Parser.parse",
            new_callable=AsyncMock,
            side_effect=ParsingError(
                "Mocked FB2 parsing failure", source_id=str(base_doc_context.source_id)
            ),
        ) as mocked_parse,
        pytest.raises(ParsingError) as exc_info,
    ):
        await parse_document_structure(context=base_doc_context)

    mocked_parse.assert_called_once()
    assert "Mocked FB2 parsing failure" in str(exc_info.value)
