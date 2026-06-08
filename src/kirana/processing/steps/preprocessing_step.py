# src/kirana/processing/steps/preprocessing_step.py

import logging
from pathlib import Path
from typing import Any

from defusedxml import ElementTree  # type: ignore[import-untyped]

# Импортируем общие модели и исключения
from kirana.processing.common.models import ExtractedMetadata, ProcessedDocContext
from kirana.processing.exceptions import (
    FileAccessError,
    MetadataExtractionError,
)
from kirana.processing.parsers.txt_plain import extract_txt_metadata, read_plaintext_file

logger = logging.getLogger(__name__)

FB2_NAMESPACES = {"fb": "http://www.gribuser.ru/xml/fictionbook/2.0"}


def _detect_format_without_extension(filepath: Path) -> str:
    """Пытается определить формат файла без расширения по сигнатуре
    (минимальный magic)."""
    try:
        with filepath.open("rb") as f:
            head = f.read(2048)
    except OSError as e:
        msg = f"Failed to read file header for format detection: {filepath}"
        raise FileAccessError(
            msg,
            source_id=None,
        ) from e

    if head.startswith(b"%PDF"):
        return "pdf"

    if b"FictionBook" in head or b"fictionbook" in head.lower():
        return "fb2"

    return "txt"


def _fb2_find_description(root: Any) -> Any:
    """Ищет тег description в корне FB2 (с namespace и без)."""
    desc = root.find("fb:description", FB2_NAMESPACES)
    if desc is not None:
        return desc
    return root.find("description")


def _fb2_find_title_info(description_el: Any) -> Any:
    """Ищет title-info внутри description."""
    return description_el.find("fb:title-info", FB2_NAMESPACES)


def _fb2_text(el: Any) -> str | None:
    """Возвращает очищенный текст элемента или None."""
    if el is None or not el.text:
        return None
    return str(el.text).strip()


def _fb2_extract_book_title(title_info: Any) -> str | None:
    """Извлекает заголовок книги из title-info."""
    book_title_el = title_info.find("fb:book-title", FB2_NAMESPACES)
    return _fb2_text(book_title_el)


def _fb2_extract_authors(title_info: Any) -> list[str]:
    """Извлекает список авторов из title-info (фамилия имя отчество)."""
    authors: list[str] = []
    for author_el in title_info.findall("fb:author", FB2_NAMESPACES):
        last_el = author_el.find("fb:last-name", FB2_NAMESPACES)
        first_el = author_el.find("fb:first-name", FB2_NAMESPACES)
        middle_el = author_el.find("fb:middle-name", FB2_NAMESPACES)
        parts = [
            p
            for p in (
                _fb2_text(last_el),
                _fb2_text(first_el),
                _fb2_text(middle_el),
            )
            if p
        ]
        if parts:
            authors.append(" ".join(parts))
    return authors


def _fb2_extract_lang(title_info: Any) -> str | None:
    """Извлекает язык из title-info."""
    lang_el = title_info.find("fb:lang", FB2_NAMESPACES)
    return _fb2_text(lang_el)


def _fb2_extract_genres(title_info: Any) -> list[str]:
    """Извлекает жанры из title-info (list comprehension)."""
    genre_els = title_info.findall("fb:genre", FB2_NAMESPACES)
    return [g.text.strip() for g in genre_els if g is not None and g.text and g.text.strip()]


def _fb2_extract_sequence(title_info: Any, filepath: Path) -> tuple[str | None, int | None]:
    """Извлекает название серии и номер из title-info.

    Возвращает (series_title, series_number).
    """
    sequence_el = title_info.find("fb:sequence", FB2_NAMESPACES)
    if sequence_el is None:
        return (None, None)
    series_title = sequence_el.get("name")
    series_title = series_title.strip() if series_title else None
    num_attr = sequence_el.get("number")
    series_number: int | None = None
    if num_attr:
        try:
            series_number = int(num_attr)
        except ValueError:
            logger.warning(
                "Не удалось распарсить номер серии '%s' как число в %s",
                num_attr,
                filepath,
            )
    return (series_title, series_number)


def _fb2_extract_doc_version(description_el: Any) -> str | None:
    """Извлекает версию документа из document-info."""
    doc_info = description_el.find("fb:document-info", FB2_NAMESPACES)
    if doc_info is None:
        return None
    version_el = doc_info.find("fb:version", FB2_NAMESPACES)
    return _fb2_text(version_el)


def _fb2_metadata_from_root(root: Any, filepath: Path) -> ExtractedMetadata:
    """Собирает ExtractedMetadata из уже распарсенного корня FB2 (без ветвлений
    по raw)."""
    description_el = _fb2_find_description(root)
    if description_el is None:
        logger.warning("Тег <description> не найден в FB2: %s", filepath)
        return ExtractedMetadata(raw={"error": "description tag not found"})

    title_info = _fb2_find_title_info(description_el)
    if title_info is None:
        logger.warning("Тег <title-info> не найден в FB2: %s", filepath)
        return ExtractedMetadata(raw={"error": "title-info tag not found in description"})

    title = _fb2_extract_book_title(title_info)
    authors = _fb2_extract_authors(title_info)
    language = _fb2_extract_lang(title_info)
    genres = _fb2_extract_genres(title_info)
    series_title, series_number = _fb2_extract_sequence(title_info, filepath)
    doc_version = _fb2_extract_doc_version(description_el)

    raw_meta = {
        k: v
        for k, v in (
            ("book_title", title),
            ("authors", authors),
            ("lang", language),
            ("genres", genres),
            ("series_title", series_title),
            ("series_number", series_number),
            ("document_version", doc_version),
        )
        if v
    }

    return ExtractedMetadata(
        title=title,
        authors=authors,
        language=language,
        series_title=series_title,
        series_number=series_number,
        raw=raw_meta,
    )


def _extract_metadata_fb2(filepath: Path) -> ExtractedMetadata:
    """Извлекает метаданные из FB2 файла.

    Парсинг и делегирование в _fb2_metadata_from_root.
    """
    logger.debug("Извлечение метаданных из FB2: %s", filepath)
    try:
        tree = ElementTree.parse(filepath)
        root = tree.getroot()
    except ElementTree.ParseError as e:
        logger.exception("Ошибка парсинга XML для FB2 файла %s", filepath)
        parse_msg = f"XML parsing error in FB2 file: {filepath}"
        raise MetadataExtractionError(parse_msg, source_id=None) from e
    except OSError as e:
        logger.exception("Ошибка чтения FB2 файла %s", filepath)
        read_msg = f"Failed to read FB2 file: {filepath}"
        raise MetadataExtractionError(read_msg, source_id=None) from e
    except Exception as e:
        logger.exception(
            "Неожиданная ошибка при извлечении метаданных из FB2 %s",
            filepath,
        )
        unexpected_msg = f"Unexpected error extracting FB2 metadata from {filepath}"
        raise MetadataExtractionError(unexpected_msg, source_id=None) from e

    return _fb2_metadata_from_root(root, filepath)


def _extract_metadata_pdf(filepath: Path) -> ExtractedMetadata:
    """Извлекает метаданные из PDF файла (заглушка; полная реализация —
    TODO)."""
    logger.info("Извлечение метаданных из PDF: %s (пока заглушка)", filepath)
    return ExtractedMetadata(
        raw={
            "filepath": str(filepath),
            "note": "PDF metadata extraction not fully implemented",
        },
    )


def _extract_metadata_txt(filepath: Path) -> ExtractedMetadata:
    """TXT: чтение шапки и эвристики (оглавление «Глава N», автор, название, язык)."""
    logger.debug("Извлечение метаданных из TXT: %s", filepath)
    try:
        text = read_plaintext_file(filepath)
    except OSError as e:
        logger.exception("Не удалось прочитать TXT для метаданных: %s", filepath)
        read_msg = f"Failed to read TXT file: {filepath}"
        raise MetadataExtractionError(read_msg, source_id=None) from e
    return extract_txt_metadata(text, filename_stem=filepath.stem)


def _extract_metadata_by_format(filepath: Path, detected_format: str) -> ExtractedMetadata:
    """Вызывает экстрактор метаданных по формату; для неизвестного формата
    возвращает заглушку."""
    if detected_format == "fb2":
        return _extract_metadata_fb2(filepath)
    if detected_format == "pdf":
        return _extract_metadata_pdf(filepath)
    if detected_format == "txt":
        return _extract_metadata_txt(filepath)
    logger.warning(
        "Для формата '%s' нет специфического экстрактора метаданных.",
        detected_format,
    )
    return ExtractedMetadata(raw={"detected_format": detected_format})


def _apply_metadata_to_context(
    context: ProcessedDocContext,
    extracted_meta: ExtractedMetadata,
) -> None:
    """Записывает извлечённые метаданные в контекст (включая язык)."""
    context.extracted_metadata = extracted_meta
    logger.info(
        "Извлечены метаданные: title=%s, авторов: %s",
        extracted_meta.title,
        len(extracted_meta.authors),
    )
    if extracted_meta.language:
        context.language = extracted_meta.language
        logger.info("Язык из метаданных: %s", context.language)


async def preprocess_file(*, context: ProcessedDocContext) -> None:
    """Выполняет предобработку: определение формата, извлечение метаданных,
    определение языка. Модифицирует context.

    Args:
    -----
        context: Контекст обработки документа.

    Raises:
    -------
        FileAccessError: Ошибка доступа.
        MetadataExtractionError: Ошибка извлечения метаданных.
    """
    logger.info(
        "Предобработка файла: %s (Source ID: %s)",
        context.filepath,
        context.source_id,
    )
    file_path_obj = Path(context.filepath)

    if not file_path_obj.exists() or not file_path_obj.is_file():
        msg = f"Файл для предобработки не найден или не является файлом: {context.filepath}"
        logger.error(msg)
        raise FileAccessError(msg, source_id=str(context.source_id))

    # 1. Определение формата
    file_suffix = file_path_obj.suffix.lstrip(".").lower()
    if not file_suffix:
        file_suffix = _detect_format_without_extension(file_path_obj)
        logger.info(
            "Файл без расширения: определён формат '%s' по сигнатуре (%s)",
            file_suffix,
            file_path_obj.name,
        )
    context.detected_format = file_suffix
    logger.info("Определен формат файла: %s", context.detected_format)

    # 2. Извлечение метаданных
    try:
        extracted_meta = _extract_metadata_by_format(file_path_obj, context.detected_format)
        _apply_metadata_to_context(context, extracted_meta)
    except MetadataExtractionError:
        raise
    except Exception as e:
        logger.exception(
            "Неожиданная ошибка при извлечении метаданных для %s",
            context.filepath,
        )
        meta_err_msg = f"Unexpected error during metadata extraction for {context.filepath}"
        raise MetadataExtractionError(
            meta_err_msg,
            source_id=str(context.source_id),
        ) from e

    # 3. Язык не определён — предупреждение
    if not context.language:
        logger.warning(
            "Язык для %s не определен. Будет использован дефолт или потребуется ручное указание.",
            context.filepath,
        )

    logger.info(
        "Предобработка для %s завершена. Формат: %s, Язык: %s",
        context.filepath,
        context.detected_format,
        context.language,
    )
