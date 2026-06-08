"""Search page: full-text search over documents."""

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


def _render_search_result(idx: int, search_result: dict[str, Any]) -> None:
    score = search_result.get("score", 0)
    content = search_result.get("content", "—")
    with st.expander(f"Результат {idx} · релевантность {score:.2f}"):
        st.write(content)
        st.markdown("**Технические детали (ID, метаданные)**")
        st.caption("chunk_id, processed_doc_id, source_id, unit_id:")
        st.code(
            f"chunk_id: {search_result.get('chunk_id')}\n"
            f"processed_doc_id: {search_result.get('processed_doc_id')}\n"
            f"source_id: {search_result.get('source_id')}\n"
            f"unit_id: {search_result.get('unit_id')}",
            language=None,
        )
        if search_result.get("metadata"):
            st.json(search_result.get("metadata"))


def page_search() -> None:
    """Страница поиска по документам."""
    st.header("🔍 Поиск по документам")
    st.markdown("Выполните полнотекстовый поиск по обработанным документам.")

    with st.form("search_form"):
        query = st.text_area("Поисковый запрос", height=100, help="Введите текст для поиска")
        col1, col2 = st.columns(2)
        with col1:
            limit = st.number_input(
                "Количество результатов",
                min_value=1,
                max_value=100,
                value=10,
                step=1,
            )
        with col2:
            filter_source_id = st.text_input(
                "Фильтр по source_id (опционально)",
                value="",
                help="UUID исходного документа",
            )
        submitted = st.form_submit_button("Поиск", use_container_width=True)

    if not submitted:
        return
    if not query.strip():
        st.error("Пожалуйста, введите поисковый запрос")
        return
    filter_metadata = None
    if filter_source_id:
        parsed = _parse_optional_uuid(filter_source_id, "source_id")
        if parsed is None:
            return
        filter_metadata = {"source_id": parsed}

    with st.spinner("Выполнение поиска..."):
        result = api_client.search_documents(
            query=query,
            limit=limit,
            filter_metadata=filter_metadata,
        )

    if not result:
        st.error("Ошибка при выполнении поиска")
        return
    results = result.get("results", [])
    total = result.get("total", 0)
    st.metric("Найдено результатов", total)
    if results:
        for idx, search_result in enumerate(results, 1):
            _render_search_result(idx, search_result)
    else:
        st.info("Результаты не найдены")
