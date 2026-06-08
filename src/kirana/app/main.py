"""Streamlit app entry: page config, sidebar, routing. No direct API calls."""

from typing import cast

import streamlit as st
from streamlit_option_menu import option_menu

from kirana.app import config
from kirana.app.ui import cache as ui_cache
from kirana.app.ui import profiling as ui_profiling
from kirana.app.ui import theme
from kirana.app.ui.pages import (
    page_dashboard,
    page_data_journey,
    page_documentation,
    page_documents_list,
    page_entities,
    page_monitoring,
    page_ner_categories,
    page_process_document,
    page_rag,
    page_search,
    page_summaries,
    page_wiki,
    page_lightrag,
)

API_BASE_URL = config.API_BASE_URL
PUBLIC_API_BASE_URL = config.PUBLIC_API_BASE_URL
SERVICES = config.SERVICES
CUSTOM_CSS = theme.CUSTOM_CSS

PAGES = [
    "Dashboard",
    "Чат",
    "Обработка",
    "Документы",
    "Путь данных",
    "Поиск",
    "Резюме",
    "Мониторинг",
    "Сущности",
    "Категории NER",
    "Вики",
    "LightRAG",
    "Документация",
]
PAGES_ICONS = [
    "speedometer2",
    "chat-dots",
    "file-earmark-text",
    "list-ul",
    "signpost-2",
    "search",
    "journal-text",
    "bar-chart-line",
    "tags",
    "gear",
    "book",
    "diagram-3",
    "journal-bookmark",
]

PAGE_HANDLERS = {
    "Dashboard": page_dashboard,
    "Чат": page_rag,
    "Обработка": page_process_document,
    "Документы": page_documents_list,
    "Путь данных": page_data_journey,
    "Поиск": page_search,
    "Резюме": page_summaries,
    "Мониторинг": page_monitoring,
    "Сущности": page_entities,
    "Категории NER": page_ner_categories,
    "Вики": page_wiki,
    "LightRAG": page_lightrag,
    "Документация": page_documentation,
}


def _render_sidebar(api_base_url: str, *, api_healthy: bool) -> str:
    """Рендер сайдбара, возвращает выбранную страницу."""
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Dashboard"

    with st.sidebar:
        st.title("📚 Kirana")
        st.markdown("**Система анализа документов**")
        st.divider()
        default_idx = max(
            0,
            PAGES.index(st.session_state.current_page)
            if st.session_state.current_page in PAGES
            else 0,
        )
        selected = option_menu(
            menu_title=None,
            options=PAGES,
            icons=PAGES_ICONS,
            menu_icon="cast",
            default_index=default_idx,
        )
        st.session_state.current_page = selected
        st.divider()
        st.markdown("### 📡 Статус системы")
        with ui_profiling.measure("health_celery_sidebar"):
            worker_status = ui_cache.get_celery_worker_status()
        col1, col2 = st.columns(2)
        with col1:
            st.success("✅ API") if api_healthy else st.error("❌ API")
        with col2:
            st.success("✅ Worker") if worker_status else st.warning("⚠️ Worker")
        st.caption(f"API: `{api_base_url}`")
        if st.button("🔄 Обновить статус", use_container_width=True):
            ui_cache.invalidate_health_cache()
            st.rerun()
        st.divider()
        with st.expander("⚙️ Сервисы и ссылки", expanded=False):
            st.markdown(f"[🌸 Flower]({SERVICES['flower']['url']}){{target=\"_blank\"}}")
            st.markdown(f"[🐰 RabbitMQ]({SERVICES['rabbitmq']['url']}){{target=\"_blank\"}}")
            st.markdown(f"[🔍 Qdrant]({SERVICES['qdrant']['url']}){{target=\"_blank\"}}")
            st.markdown(
                f"[🔎 Elasticsearch]({SERVICES['elasticsearch']['url']}){{target=\"_blank\"}}",
            )
            st.markdown(f"[📖 Вики]({SERVICES['wiki']['url']}){{target=\"_blank\"}}")
            st.markdown(
                f"[🕸️ LightRAG]({SERVICES['lightrag']['url']}){{target=\"_blank\"}}",
            )
            st.caption("Swagger: " + f"[Docs]({PUBLIC_API_BASE_URL}/docs)")
        st.divider()
        st.caption("**Kirana** · анализ документов · v0.1.0")
        ui_profiling.render_profile_sidebar_toggle()
    return cast("str", selected)


def main() -> None:
    """Главная функция Streamlit приложения."""
    ui_profiling.begin_rerun()
    st.set_page_config(
        page_title="Kirana - Система анализа документов",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    selected: str | None = None
    try:
        st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
        with ui_profiling.measure("health_main"):
            api_healthy = ui_cache.check_api_health()
        with ui_profiling.measure("sidebar_total"):
            selected = _render_sidebar(API_BASE_URL, api_healthy=api_healthy)

        if not api_healthy and selected not in ("Dashboard", "Мониторинг", "Путь данных"):
            st.error(f"⚠️ API недоступен по адресу {API_BASE_URL}")
            st.info("Убедитесь, что API сервер запущен и доступен.")
            st.markdown("""
            ### 🔧 Как запустить API:

            ```bash
            cd src/kirana
            uvicorn kirana.api.main:app --reload --host 0.0.0.0 --port 8000
            ```

            Или через docker-compose:

            ```bash
            cd src/kirana/infra/docker
            docker-compose up -d
            ```
            """)
            st.stop()

        if selected == "Обработка" and not ui_cache.get_celery_worker_status():
            st.error(
                "Celery worker недоступен: задачи обработки не выполняются. "
                "Проверьте контейнер `celery-worker`, логи и эндпоинт `/api/v1/health/ready` (checks.celery).",
            )
            st.info(
                "Запустите worker (например `docker compose up` в `src/kirana/infra/docker`) "
                "или локально: `celery -A kirana.tasks.app worker`.",
            )
            st.stop()

        handler = PAGE_HANDLERS.get(selected)
        if handler:
            with ui_profiling.measure("page_handler"):
                handler()
    finally:
        ui_profiling.finalize_rerun(page=selected)
        ui_profiling.render_profile_panel()
