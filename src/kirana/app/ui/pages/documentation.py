"""Documentation page: Swagger and MkDocs links."""

import streamlit as st

from kirana.app import config
from kirana.config.settings import settings

PUBLIC_API_BASE_URL = config.PUBLIC_API_BASE_URL


def page_documentation() -> None:
    """Страница с документацией."""
    st.header("📚 Документация")
    st.markdown("Доступные типы документации для работы с системой Kirana.")

    st.subheader("🔍 Swagger API Docs")
    st.markdown(
        "Интерактивная документация API с возможностью тестирования endpoints в реальном времени.",
    )
    swagger_url = f"{PUBLIC_API_BASE_URL}/docs"
    st.markdown(f"**URL:** `{swagger_url}`")
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("📖 Открыть Swagger", use_container_width=True):
            st.markdown(
                f'<meta http-equiv="refresh" content="0; url={swagger_url}">',
                unsafe_allow_html=True,
            )
            st.success(f"Открываю [Swagger API Docs]({swagger_url})")
    with col2:
        st.info("💡 Swagger автоматически генерируется из кода API и всегда актуален.")

    st.divider()
    st.subheader("📖 MkDocs")
    st.markdown(
        "Полная документация проекта: архитектура, модули, примеры использования и руководства.",
    )
    mkdocs_url = settings.mkdocs_url.replace("http://api:", "http://localhost:").replace(
        "http://api/",
        "http://localhost/",
    )
    st.markdown(f"**URL:** `{mkdocs_url}`")
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("📚 Открыть MkDocs", use_container_width=True):
            st.markdown(
                f'<meta http-equiv="refresh" content="0; url={mkdocs_url}">',
                unsafe_allow_html=True,
            )
            st.success(f"Открываю [MkDocs]({mkdocs_url})")
    with col2:
        st.info("💡 MkDocs содержит подробную документацию по архитектуре и использованию системы.")

    st.divider()
    st.subheader("ℹ️ О документации")
    with st.expander("📋 Типы документации"):
        st.markdown("""
        **Swagger API Docs:**
        - Автоматически генерируется из кода
        - Интерактивное тестирование API
        - Всегда актуальная информация об endpoints
        - Схемы запросов и ответов

        **MkDocs:**
        - Ручная документация проекта
        - Архитектурные решения
        - Примеры использования
        - Руководства по настройке
        """)
    with st.expander("🔧 Настройка URL MkDocs"):
        st.markdown(f"""
        URL для MkDocs можно настроить через переменную окружения `MKDOCS_URL`.

        **Текущее значение:** `{mkdocs_url}`

        **Примеры:**
        - Локальный сервер: `http://localhost:8000/docs/mkdocs`
        - GitHub Pages: `https://your-username.github.io/linter_polygon/`
        - Отдельный сервер: `https://docs.example.com`
        """)
