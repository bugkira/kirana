"""Documents list page: list and filter documents."""

from typing import Any

import streamlit as st

from kirana.app import api_client

STATUS_EMOJI = {"completed": "✅", "processing": "⏳", "pending": "⏸️", "failed": "❌"}
# как отображать статус текстом (success/info/error/warning)
_STATUS_DISPLAY = {
    "completed": ("success", st.success),
    "processing": ("info", st.info),
    "failed": ("error", st.error),
    "pending": ("warning", st.warning),
}


def _render_status_badge(status: str) -> None:
    display = _STATUS_DISPLAY.get(status, ("warning", st.warning))
    display[1](status)


def _render_doc_row(doc: dict[str, Any]) -> None:
    """Отрисовка одной строки документа: expander с полями и кнопками."""
    fname = doc.get("original_filename", "Без имени")
    status = doc.get("status", "unknown")
    source_id = doc.get("source_id")
    emoji = STATUS_EMOJI.get(status, "❓")
    with st.expander(f"{emoji} {fname} — {status}"):
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Статус:**")
            _render_status_badge(status)
            st.write("**Добавлен:**")
            st.write(doc.get("added_timestamp", "N/A"))
        with col2:
            if status == "completed" and st.button(
                "💬 Чат по этому документу",
                key=f"chat_{source_id}",
                use_container_width=True,
            ):
                st.session_state.rag_filter_source_id = str(source_id)
                if "rag_filter_source_id_input" in st.session_state:
                    del st.session_state["rag_filter_source_id_input"]
                st.session_state.current_page = "Чат"
                st.rerun()
            if st.button(
                "🔄 Обновить статус",
                key=f"refresh_{source_id}",
                use_container_width=True,
            ):
                st.session_state["_refresh_doc_id"] = str(source_id)
                st.rerun()
            if st.session_state.get("_refresh_doc_id") == str(source_id):
                status_result = api_client.get_document_status(str(source_id))
                if status_result and status_result.get("_client_error"):
                    st.error(status_result["_client_error"])
                elif status_result:
                    st.markdown("**Ответ API по статусу**")
                    st.json(status_result)
                st.session_state["_refresh_doc_id"] = None
        st.markdown("**ID (для фильтров)**")
        st.caption("source_id:")
        st.code(str(source_id), language=None)


def page_documents_list() -> None:
    """Страница списка документов."""
    st.header("📚 Список документов")
    col1, col2 = st.columns(2)
    with col1:
        status_filter = st.selectbox(
            "Фильтр по статусу",
            options=[None, "pending", "processing", "completed", "failed"],
            format_func=lambda x: "Все" if x is None else x,
        )
    with col2:
        limit = st.number_input(
            "Количество записей",
            min_value=1,
            max_value=1000,
            value=100,
            step=10,
        )

    if not st.button("Обновить список", use_container_width=True):
        st.info("Нажмите 'Обновить список' для загрузки документов")
        return

    with st.spinner("Загрузка списка документов..."):
        result = api_client.list_documents(skip=0, limit=limit, status_filter=status_filter)

    if result.get("_client_error"):
        st.error(result["_client_error"])
        return

    documents = result.get("documents", [])
    total = result.get("total", 0)
    st.metric("Всего документов", total)
    if not documents:
        st.info("Документы не найдены")
        return
    for doc in documents:
        _render_doc_row(doc)
