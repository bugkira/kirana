"""Entities page: search named entities."""

from typing import Any
from uuid import UUID

import streamlit as st

from kirana.app import api_client


def _parse_optional_uuid(value: str, error_label: str) -> str | None:
    """Парсит опциональный UUID; при ошибке показывает st.error и возвращает
    None."""
    if not value:
        return None
    try:
        return str(UUID(value))
    except ValueError:
        st.error(f"Неверный формат UUID для {error_label}")
        return None


def _render_entity(entity: dict[str, Any]) -> None:
    """Отрисовка содержимого одной сущности (вызывается внутри expander)."""
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Имя сущности:**")
        st.write(entity.get("entity_text", "N/A"))
        st.write("**Тип сущности:**")
        st.write(entity.get("entity_type", "N/A"))
        confidence = entity.get("confidence_score")
        st.write("**Confidence Score:**")
        st.write(f"{confidence:.3f}" if confidence is not None else "N/A")
    with col2:
        st.write("**Mention ID:**")
        st.code(str(entity.get("mention_id")), language=None)
        st.write("**Chunk ID:**")
        st.code(str(entity.get("chunk_id")), language=None)
        st.write("**Unit ID:**")
        st.code(str(entity.get("unit_id")), language=None)
    col3, col4 = st.columns(2)
    with col3:
        st.write("**Document ID:**")
        st.code(str(entity.get("processed_doc_id")), language=None)
    with col4:
        st.write("**NER Model:**")
        st.write(entity.get("ner_model_used", "N/A"))
    start = entity.get("start_offset_in_chunk")
    end = entity.get("end_offset_in_chunk")
    if start is not None and end is not None:
        st.write(f"**Позиция в чанке:** {start}-{end}")


def page_entities() -> None:
    """Страница поиска сущностей."""
    st.header("🏷️ Поиск сущностей")
    st.markdown("Поиск именованных сущностей в обработанных документах.")

    entity_types = api_client.get_entity_types()
    entity_type_options = [None] + (entity_types or [])

    with st.form("entities_search_form"):
        col1, col2 = st.columns(2)
        with col1:
            entity_text = st.text_input(
                "Имя сущности",
                value="",
                help="Поиск по имени сущности (частичное совпадение)",
            )
        with col2:
            entity_type = st.selectbox(
                "Тип сущности",
                options=entity_type_options,
                format_func=lambda x: "Все типы" if x is None else x,
                help="Фильтр по категории сущности",
            )
        col3, col4 = st.columns(2)
        with col3:
            processed_doc_id = st.text_input(
                "ID документа (опционально)",
                value="",
                help="UUID обработанного документа",
            )
        with col4:
            unit_id = st.text_input(
                "ID единицы (опционально)",
                value="",
                help="UUID структурной единицы",
            )
        col5, col6 = st.columns(2)
        with col5:
            limit = st.number_input(
                "Количество результатов",
                min_value=1,
                max_value=500,
                value=50,
                step=10,
            )
        with col6:
            skip = st.number_input("Пропустить результатов", min_value=0, value=0, step=10)
        submitted = st.form_submit_button("Поиск", use_container_width=True)

    if not submitted:
        return
    processed_uuid = _parse_optional_uuid(processed_doc_id, "ID документа")
    unit_uuid = _parse_optional_uuid(unit_id, "ID единицы")
    if (processed_doc_id and processed_uuid is None) or (unit_id and unit_uuid is None):
        return

    with st.spinner("Выполнение поиска сущностей..."):
        result = api_client.search_entities(
            entity_text=entity_text or None,
            entity_type=entity_type,
            processed_doc_id=processed_uuid,
            unit_id=unit_uuid,
            limit=limit,
            skip=skip,
        )

    if not result:
        st.error("Ошибка при выполнении поиска сущностей")
        return

    results = result.get("results", [])
    total = result.get("total", 0)
    st.metric("Найдено сущностей", total)
    if not results:
        st.info("Сущности не найдены")
        return
    for idx, entity in enumerate(results, 1):
        with st.expander(
            f"{idx}. {entity.get('entity_text', 'N/A')} ({entity.get('entity_type', 'N/A')})",
        ):
            _render_entity(entity)
    if total > limit:
        st.info(
            f"Показано {len(results)} из {total} результатов. Используйте пагинацию для просмотра остальных.",
        )
