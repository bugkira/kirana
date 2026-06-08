# src/kirana/processing/parsers/fb2_parser.py

import logging
from uuid import UUID, uuid4

from defusedxml import ElementTree  # type: ignore[import-untyped]
from xml.etree.ElementTree import Element

from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
)
from kirana.processing.exceptions import FileAccessError, ParsingError
from kirana.processing.parsers.base import BaseParser

logger = logging.getLogger(__name__)

FB_NAMESPACE = {"fb": "http://www.gribuser.ru/xml/fictionbook/2.0"}


def _get_element_text_recursively(element: Element) -> str:
    """Рекурсивно извлекает весь текстовый контент из XML-элемента и его
    потомков, очищая его от тегов и сохраняя текстовое содержимое.

    Тег <empty-line/> заменяется на два переноса строки для имитации
    пустого абзаца. Остальные теги форматирования (strong, emphasis и
    т.д.) просто удаляются, оставляя их текстовое содержимое.
    """
    text_parts = []
    if element.text:
        text_parts.append(element.text)

    for child in element:
        if child.tag == "empty-line":
            text_parts.append("\n\n")  # Добавляем два переноса как пустую строку

        else:
            text_parts.append(
                _get_element_text_recursively(child),
            )  # Рекурсивный вызов для дочерних
        if child.tag == "p":
            text_parts.append("\n")
        if child.tag == "title":
            text_parts.append("\n")

        if child.tail:  # Текст после дочернего элемента (важно для смешанного контента)
            text_parts.append(child.tail)

    # Собираем текст, удаляем лишние пробелы между частями, если они есть.
    # Используем ' '.join, а затем убираем множественные пробелы и пустые строки,
    # которые могли образоваться из-за strip() и пустого element.text
    full_text = "".join(filter(None, text_parts))

    # Нормализация пробелов и пустых строк
    # Заменяем множественные пробелы одним
    while "  " in full_text:
        full_text = full_text.replace("  ", " ")
    # Заменяем последовательности \n\n\n... на \n\n
    while "\n\n\n" in full_text:
        full_text = full_text.replace("\n\n\n", "\n\n")

    return full_text


class Fb2Parser(BaseParser):
    """Парсер для формата FB2."""

    @classmethod
    def get_supported_formats(cls) -> list[str]:
        return ["fb2"]

    async def parse(
        self,
        *,
        filepath: str,
        context: ProcessedDocContext,
    ) -> list[StructuredUnitInternal]:
        logger.info(
            "Начало парсинга FB2 файла: %s для source_id: %s",
            filepath,
            context.source_id,
        )
        all_units: list[StructuredUnitInternal] = []

        try:
            tree = ElementTree.parse(filepath)
            root = tree.getroot()
        except FileNotFoundError as e:
            msg = f"Файл FB2 не найден: {filepath}"
            logger.exception(msg)
            raise FileAccessError(msg, source_id=str(context.source_id)) from e
        except ElementTree.ParseError as e:
            msg = f"Ошибка XML парсинга в FB2 файле {filepath}: {e}"
            logger.exception(msg)
            raise ParsingError(msg, source_id=str(context.source_id)) from e
        except Exception as e:
            msg = f"Неожиданная ошибка при инициализации парсинга FB2 {filepath}: {e}"
            logger.exception(msg)
            raise ParsingError(msg, source_id=str(context.source_id)) from e

        body_tags = root.findall(".//fb:body", FB_NAMESPACE)
        if not body_tags:
            logger.warning(
                "Тег <body> не найден в %s с namespace. Попытка найти без namespace.",
                filepath,
            )
            body_tags = root.findall(".//body")
            if not body_tags:
                logger.error("Тег <body> не найден в %s. Парсинг невозможен.", filepath)
                msg = f"Тег <body> не найден в FB2: {filepath}"
                raise ParsingError(
                    msg,
                    source_id=str(context.source_id),
                )

        # Этот счетчик должен быть вне цикла по body_tags, если мы хотим сквозную нумерацию
        # корневых секций из ВСЕХ body (если их несколько)
        # Но для каждого body секции начинаются со своего sequence_order, который потом инкрементится.
        # `sequence_start_index_ref` - это именно REF, его значение МЕНЯЕТСЯ рекурсивной функцией.
        # Поэтому он должен инициализироваться КАЖДЫЙ РАЗ для нового `body_element` или нового уровня.
        # Здесь `global_section_order` будет отслеживать общий порядок корневых секций из всех body.

        for body_element in body_tags:
            # `current_body_root_section_order_ref` передается для секций ВНУТРИ этого body.
            # Их нумерация начинается с 0 для каждого body.
            # Или, если мы хотим сквозную нумерацию, передаем `global_section_order_counter`.
            # Решим пока, что sequence_order относится к текущему родителю (body или section)
            current_body_section_order_ref = [0]
            self._parse_sections_recursively(
                element=body_element,
                parent_internal_id=None,
                all_units=all_units,
                source_id=context.source_id,
                current_level=1,  # Первый уровень секций относительно body
                sequence_start_index_ref=current_body_section_order_ref,  # Отдельный счетчик для этого body
            )
            # `global_section_order_counter` не обновляется здесь, т.к.
            # `sequence_order` в `StructuredUnitInternal` относится к локальному контексту родителя.
            # Если бы у нас была `document_root_unit` (сам body), то его sequence_order_counter
            # использовался бы для `sequence_order` первых `section` в нем.

        if not all_units and body_tags:
            logger.warning(
                "В файле %s не найдено ни одной <section> внутри <body>. "
                "Извлекаем весь текст из первого body как один юнит.",
                filepath,
            )
            first_body = body_tags[0]
            body_text = _get_element_text_recursively(first_body)
            if body_text:
                body_title_tag = first_body.find(".//fb:title", FB_NAMESPACE) or first_body.find(
                    ".//title",
                )
                body_title = (
                    _get_element_text_recursively(body_title_tag)
                    if body_title_tag is not None
                    else "Основное содержимое"
                )

                all_units.append(
                    StructuredUnitInternal(
                        unit_type="document_body",
                        sequence_order=0,
                        title=body_title,
                        parsing_method="fb2_full_body",
                        source_id=context.source_id,
                        text_content=body_text,
                        level=0,
                        parent_internal_id=None,
                    ),
                )

        if not all_units:
            logger.warning("Не удалось извлечь структурные единицы из FB2: %s", filepath)

        logger.info(
            "Парсинг FB2 файла %s завершен. Извлечено %s юнитов.",
            filepath,
            len(all_units),
        )
        return all_units

    def _parse_sections_recursively(
        self,
        element: Element,
        parent_internal_id: str | None,
        all_units: list[StructuredUnitInternal],
        source_id: UUID,
        current_level: int,
        sequence_start_index_ref: list[int],  # Mutable list for pass-by-reference like behavior
    ) -> None:
        # Ищем только прямые дочерние <section> текущего элемента 'element'
        for child_element in element.findall("./fb:section", FB_NAMESPACE):
            current_sequence_order = sequence_start_index_ref[0]
            sequence_start_index_ref[0] += 1

            unit_internal_id = f"unit_{current_level}_{current_sequence_order}_{uuid4().hex[:6]}"

            title_text = "Без заголовка"
            # Ищем title только как прямой потомок child_element (текущей секции)
            title_tag = child_element.find("./fb:title", FB_NAMESPACE)
            if title_tag is None:  # Попытка без namespace
                title_tag = child_element.find("./title")

            if title_tag is not None:
                cleaned_title_text = _get_element_text_recursively(title_tag)
                if cleaned_title_text:
                    title_text = cleaned_title_text

            # Важно: Извлекаем ВЕСЬ текст из `child_element` (текущей <section>)
            full_cleaned_text = _get_element_text_recursively(child_element)

            unit = StructuredUnitInternal(
                unit_type="section",
                sequence_order=current_sequence_order,
                title=title_text,
                parsing_method="fb2_section",
                text_content=full_cleaned_text,
                source_id=source_id,
                level=current_level,
                internal_id=unit_internal_id,
                parent_internal_id=parent_internal_id,
            )
            all_units.append(unit)
            logger.debug(
                "Добавлен юнит (ID: %s, Уровень: %s, Заголовок: '%s...', Parent: %s, Порядок: %s)",
                unit_internal_id,
                current_level,
                title_text[:50] if title_text else "",
                parent_internal_id,
                current_sequence_order,
            )

            # Рекурсивный вызов для вложенных секций этой `child_element`
            # Каждая вложенная структура секций будет иметь свой счетчик sequence_order,
            # начинающийся с 0.
            nested_sequence_start_index_ref = [0]
            self._parse_sections_recursively(
                element=child_element,  # Передаем текущую <section> для поиска в ней <section>
                parent_internal_id=unit_internal_id,
                all_units=all_units,
                source_id=source_id,
                current_level=current_level + 1,
                sequence_start_index_ref=nested_sequence_start_index_ref,
            )
