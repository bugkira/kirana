"""Summaries page: view chunk/unit/document summaries and structure."""

from collections.abc import Callable
from typing import Any
from uuid import UUID

import streamlit as st

from kirana.app import api_client

# Конфиг по типу: (функция загрузки, заголовок блока)
_SUMMARY_LOADERS: dict[
    str,
    tuple[
        Callable[[str], dict[str, Any]],
        str,
    ],
] = {
    "chunk": (api_client.get_chunk_summary, "Резюме чанка"),
    "unit": (api_client.get_unit_summary, "Резюме структурной единицы"),
    "document": (api_client.get_document_summary, "Резюме документа"),
}

# Примеры UUID из текущей БД (Пиковая Дама, Я и мой летучий мышь)
_OBJECT_TYPE_HELP: dict[str, str] = {
    "chunk": (
        "UUID чанка. Пример (Пиковая Дама): "
        "2d904819-9df4-4b83-9de9-398512874c7f. "
        "Пример (Я и мой летучий мышь): ca2e2f8c-9c92-459b-b2f3-63ff15d1a34c."
    ),
    "unit": (
        "UUID структурной единицы. Резюме единицы появляется после RAPTOR-суммаризации. "
        "Пример с резюме (Я и мой летучий мышь, глава 3): "
        "cf06614e-f9c1-4519-bdfa-4a5968436e09. "
        "Единица без резюме (Пиковая Дама, только chunk-summary): "
        "afd90f44-88ea-4ed4-a4bc-14f5d7f5e522."
    ),
    "document": (
        "UUID processed_doc_id. Пример с резюме корневых единиц: "
        "ffb310f2-a0da-4c92-b10d-53c1c820313c (Я и мой летучий мышь). "
        "Документ только с резюме чанков: dd29aeb7-5769-4453-9212-7b7fa4a8fc67."
    ),
    "structure": (
        "UUID processed_doc_id для дерева структуры. Пример: "
        "dd29aeb7-5769-4453-9212-7b7fa4a8fc67 (Пиковая Дама)."
    ),
}


def _render_summary(result: dict[str, Any], title: str) -> None:
    """Отрисовка одного блока «резюме»: заголовок, json, текст резюме."""
    st.subheader(title)
    st.json(result)
    st.divider()
    st.write("**Текст резюме:**")
    st.write(result.get("summary_text", "N/A"))


def _render_structure_node_body(node: dict[str, Any]) -> None:
    """Содержимое узла дерева структуры (без expander)."""
    unit_type = node.get("unit_type", "unknown")
    unit_id = node.get("unit_id", "N/A")
    st.write(f"**ID:** {unit_id}")
    st.write(f"**Тип:** {unit_type}")
    st.write(f"**Порядок:** {node.get('sequence_order', 'N/A')}")
    summary = node.get("summary")
    if summary:
        st.write("**Резюме:**")
        st.write(summary.get("summary_text", "N/A"))


def _render_structure_node(node: dict[str, Any], level: int = 0) -> None:
    """Рекурсивно рисует узел дерева структуры документа."""
    unit_type = node.get("unit_type", "unknown")
    title = node.get("title", "Без названия")
    children = node.get("children", [])
    if level == 0:
        with st.expander(f"{unit_type}: {title}"):
            _render_structure_node_body(node)
            if children:
                st.write(f"**Дочерние элементы:** {len(children)}")
                for child in children:
                    _render_structure_node(child, level + 1)
        return
    indent = " " * level
    st.markdown(f"{indent}**{unit_type}: {title}**")
    with st.container():
        _render_structure_node_body(node)
        if children:
            st.caption(f"Дочерние элементы: {len(children)}")
            for child in children:
                _render_structure_node(child, level + 1)


def _render_structure(result: dict[str, Any]) -> None:
    """Отрисовка ответа «структура документа»: json и дерево узлов."""
    st.subheader("Структура документа")
    st.json(result)
    structure = result.get("structure", [])
    if not structure:
        st.info("Структура документа пуста")
        return
    st.divider()
    st.subheader("Дерево структуры")
    for root_node in structure:
        _render_structure_node(root_node)


def page_summaries() -> None:
    """Страница просмотра резюме и структуры документов."""
    st.header("📋 Резюме и структура документов")
    st.markdown("Просмотр резюме чанков, структурных единиц и документов.")

    object_type = st.radio(
        "Тип объекта",
        options=["chunk", "unit", "document", "structure"],
        horizontal=True,
    )
    object_id = st.text_input(
        "ID объекта",
        value="",
        help=_OBJECT_TYPE_HELP[object_type],
    )

    if not st.button("Получить информацию", use_container_width=True):
        return

    if not object_id:
        st.error("Пожалуйста, введите ID объекта")
        return
    try:
        UUID(object_id)
    except ValueError:
        st.error("Неверный формат UUID")
        return

    with st.spinner("Загрузка информации..."):
        if object_type == "structure":
            result = api_client.get_document_structure(object_id)
            if result.get("_client_error"):
                st.error(result["_client_error"])
            else:
                _render_structure(result)
            return

        loader, title = _SUMMARY_LOADERS[object_type]
        result = loader(object_id)
        if result.get("_client_error"):
            st.error(result["_client_error"])
        else:
            _render_summary(result, title)
