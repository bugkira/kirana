"""Process document page: upload and process documents."""

import time
from datetime import datetime
from datetime import timezone as _timezone

try:
    from datetime import UTC  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    UTC = _timezone.utc  # type: ignore[assignment]

import streamlit as st

from kirana.app import api_client, config
from kirana.app.ui import theme

CUSTOM_CSS = theme.CUSTOM_CSS
MAX_UPLOAD_FILE_SIZE_MB = config.MAX_UPLOAD_FILE_SIZE_MB
LIBRARY_RAW_DIR = config.LIBRARY_RAW_DIR
STATUS_POLL_MAX_CHECKS = config.STATUS_POLL_MAX_CHECKS
STATUS_POLL_INTERVAL_SEC = config.STATUS_POLL_INTERVAL_SEC

# статус -> (progress 0–100, подпись для UI)
_STATUS_UI = {
    "pending": (10, "⏸️ Ожидание"),
    "processing": (50, "⏳ Обработка"),
    "incomplete": (45, "⏳ Векторизация и обогащение"),
    "completed": (100, "✅ Завершено"),
    "completed_with_warnings": (100, "✅ Завершено с предупреждениями"),
    "failed": (100, "❌ Ошибка"),
}
STATUS_EMOJI = {
    "completed": "✅",
    "completed_with_warnings": "⚠️",
    "processing": "⏳",
    "incomplete": "⏳",
    "pending": "⏸️",
    "failed": "❌",
}


def _render_status_timeout_actions(source_id: str) -> None:
    st.warning(
        "⏱️ Превышено время ожидания в этом окне. Задача может ещё выполняться — "
        "проверьте статус на странице **Документы** или в Flower (Celery).",
    )
    if st.button("🔄 Обновить статус сейчас", key=f"one_shot_status_{source_id}"):
        snap = api_client.get_document_status(source_id)
        if snap and snap.get("_client_error"):
            st.error(snap["_client_error"])
        elif snap:
            st.json(snap)
        else:
            st.warning("Нет ответа от API.")


def _render_processing_status(  # noqa: PLR0912
    source_id: str,
    max_checks: int | None = None,
    interval: int | None = None,
) -> bool:
    """Опрос статуса, отрисовка прогресса.

    Возвращает True, если дошли до completed/failed.
    """
    max_checks = max_checks if max_checks is not None else STATUS_POLL_MAX_CHECKS
    interval = interval if interval is not None else STATUS_POLL_INTERVAL_SEC
    status_placeholder = st.empty()
    progress_bar = st.progress(0)
    for i in range(max_checks):
        status_result = api_client.get_document_status(source_id)
        if status_result and status_result.get("_client_error"):
            status_placeholder.error(status_result["_client_error"])
            return False
        if not status_result:
            if i < max_checks - 1:
                time.sleep(interval)
            continue
        status = status_result.get("status", "unknown")
        progress, status_text = _STATUS_UI.get(status, (0, "❓ Неизвестно"))
        progress_bar.progress(progress / 100)
        stage = status_result.get("pipeline_stage")
        idx_stat = status_result.get("indexing_status")
        stage_html = (
            f"<p><strong>Этап пайплайна:</strong> <code>{stage}</code></p>" if stage else ""
        )
        idx_html = (
            f"<p><strong>Статус индексации:</strong> <code>{idx_stat}</code></p>"
            if idx_stat
            else ""
        )
        status_placeholder.markdown(
            f'<div class="processing-status"><h4>{status_text}</h4>'
            f'<p><strong>Статус:</strong> {status}</p>'
            f"{stage_html}{idx_html}"
            f'<p><strong>Обновлено:</strong> {datetime.now(UTC).strftime("%H:%M:%S")}</p></div>',
            unsafe_allow_html=True,
        )
        if status in ("completed", "completed_with_warnings", "failed"):
            if status == "failed":
                st.error("❌ Произошла ошибка при обработке документа")
                idx_err = status_result.get("indexing_error")
                if idx_err:
                    st.caption("Детали индексации (Elasticsearch / сохранение)")
                    st.code(idx_err[:2000], language="text")
            elif status == "completed_with_warnings":
                st.warning("⚠️ Обработка завершена с предупреждениями")
            else:
                st.success("🎉 Документ успешно обработан!")
            with st.expander("📊 Детальная информация"):
                st.json(status_result)
            return True
        if i < max_checks - 1:
            time.sleep(interval)
    _render_status_timeout_actions(source_id)
    return False


def _render_history_item(source_id: str) -> None:
    """Отрисовка одной задачи в блоке «История обработки»."""
    status_result = api_client.get_document_status(source_id)
    if status_result and status_result.get("_client_error"):
        with st.expander(f"❓ {source_id[:8]}… — ошибка запроса"):
            st.error(status_result["_client_error"])
        return
    if not status_result:
        return
    status = status_result.get("status", "unknown")
    emoji = STATUS_EMOJI.get(status, "❓")
    filename = status_result.get("original_filename", "Неизвестно")
    with st.expander(f"{emoji} {filename} - {status}"):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**ID:** `{source_id}`")
            st.write(f"**Статус:** {status}")
        with col2:
            st.write(f"**Добавлен:** {status_result.get('added_timestamp', 'N/A')}")
        if st.button("🔄 Обновить статус", key=f"refresh_{source_id}"):
            st.rerun()


def page_process_document() -> None:
    """Страница обработки документов."""
    st.header("📄 Обработка документов")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("""
    Загрузите **FB2** для полноценного MVP-пайплайна (парсинг, структура, индексация).
    Процесс включает:
    - Парсинг документа
    - Разбиение на чанки
    - Векторизацию
    - NER (GLiNER), кореференцию и краткие резюме чанков (нужен LLM на стороне worker)
    - Сохранение в PostgreSQL, Elasticsearch и Qdrant
    """)

    LIBRARY_RAW_DIR.mkdir(parents=True, exist_ok=True)
    uploaded_file = st.file_uploader(
        "Выберите файл для обработки",
        type=["fb2"],
        help="MVP: поддерживается полноценно только FictionBook 2 (.fb2). Другие форматы в API — заглушки или не подключены.",
    )

    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        st.markdown(
            f'<div class="processing-status">📎 <strong>Файл:</strong> {uploaded_file.name} ({file_size_mb:.2f} MB)</div>',
            unsafe_allow_html=True,
        )
        if file_size_mb > MAX_UPLOAD_FILE_SIZE_MB:
            st.error(
                f"Файл слишком большой: {file_size_mb:.2f}MB (максимум {MAX_UPLOAD_FILE_SIZE_MB}MB)",
            )
            st.stop()

    with st.form("process_document_form"):
        with st.expander("⚙️ Дополнительные параметры обработки", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                chunk_size = st.number_input(
                    "Размер чанка",
                    min_value=100,
                    max_value=5000,
                    value=1000,
                    step=100,
                    help="Размер чанка в символах или токенах",
                )
            with col2:
                chunk_overlap = st.number_input(
                    "Перекрытие чанков",
                    min_value=0,
                    max_value=1000,
                    value=200,
                    step=50,
                    help="Перекрытие между соседними чанками",
                )
            chunker_strategy = st.selectbox(
                "Стратегия чанкинга",
                options=["recursive_character", "token_overlap"],
                index=0,
                help="Метод разбиения текста на чанки",
            )
            embedding_model = st.text_input(
                "Модель векторизации (опционально)",
                value="",
                help="Оставьте пустым для модели по умолчанию",
            )
            qdrant_collection_name = st.text_input(
                "Имя коллекции Qdrant (опционально)",
                value="",
                help="Оставьте пустым для коллекции по умолчанию",
            )

        submitted = st.form_submit_button("Обработать документ", use_container_width=True)

        if submitted:
            if uploaded_file is None:
                st.error("Пожалуйста, загрузите файл")
                return

            with st.spinner("Сохранение файла..."):
                timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                safe_filename = f"{timestamp}_{uploaded_file.name}"
                filepath = LIBRARY_RAW_DIR / safe_filename
                with filepath.open("wb") as f:
                    f.write(uploaded_file.getvalue())
                absolute_filepath = str(filepath.absolute())
                st.success(f"Файл сохранен: {absolute_filepath}")

            with st.spinner("Отправка документа на обработку..."):
                result = api_client.process_document(
                    filepath=absolute_filepath,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    chunker_strategy=chunker_strategy,
                    embedding_model=embedding_model or None,
                    qdrant_collection_name=qdrant_collection_name or None,
                )

            if result.get("_client_error"):
                st.error(result["_client_error"])
                return

            st.success("✅ Документ успешно отправлен на обработку!")
            source_id = result["source_id"]
            st.info(f"🆔 **Source ID:** `{source_id}`")

            if "processing_tasks" not in st.session_state:
                st.session_state.processing_tasks = []
            st.session_state.processing_tasks.append(source_id)

            st.subheader("⏳ Отслеживание обработки")
            _render_processing_status(source_id)

    if "processing_tasks" in st.session_state and st.session_state.processing_tasks:
        st.divider()
        st.subheader("📋 История обработки")
        for source_id in reversed(st.session_state.processing_tasks[-10:]):
            _render_history_item(source_id)
