"""LightRAG sidecar — переадресация на веб-UI sidecar-сервиса."""

import streamlit as st

from kirana.app import config
from kirana.app.ui import theme

CUSTOM_CSS = theme.CUSTOM_CSS
# Публичный URL для браузера (compose: LIGHTRAG_PORT → 18080 по умолчанию).
LIGHTRAG_PUBLIC_URL = config.SERVICES["lightrag"]["url"]


def page_lightrag() -> None:
    """Страница «LightRAG»: ссылка на sidecar (profile lightrag в docker-compose)."""
    st.header("🕸️ LightRAG")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        "Внешний RAG-движок (sidecar). Запуск: "
        "`docker compose --profile lightrag up -d lightrag`.",
    )
    st.markdown(f"**URL:** `{LIGHTRAG_PUBLIC_URL}`")
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🕸️ Открыть LightRAG", use_container_width=True):
            st.markdown(
                f'<meta http-equiv="refresh" content="0; url={LIGHTRAG_PUBLIC_URL}">',
                unsafe_allow_html=True,
            )
            st.success(f"Открываю [LightRAG]({LIGHTRAG_PUBLIC_URL})")
    with col2:
        st.link_button(
            "↗ Открыть в новой вкладке",
            LIGHTRAG_PUBLIC_URL,
            use_container_width=True,
        )
    st.divider()
    st.caption("Health: `{}/health`".format(LIGHTRAG_PUBLIC_URL.rstrip("/")))
