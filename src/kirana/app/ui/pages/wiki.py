"""MediaWiki (Kirana Wiki) — переадресация на локальную вики."""

import streamlit as st

from kirana.app import config
from kirana.app.ui import theme

CUSTOM_CSS = theme.CUSTOM_CSS
# Публичный URL вики для браузера (compose: MEDIAWIKI_PORT → 8080 по умолчанию).
WIKI_PUBLIC_URL = config.SERVICES["wiki"]["url"]


def page_wiki() -> None:
    """Страница «Вики»: ссылка на MediaWiki UI (profile wiki в docker-compose)."""
    st.header("📖 Вики")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        "Локальная MediaWiki — четвёртая ось хранения и публикация черновиков fandom_wiki. "
        "Запуск: `make -C src/kirana/infra wiki-up`.",
    )
    st.markdown(f"**URL:** `{WIKI_PUBLIC_URL}`")
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("📖 Открыть вики", use_container_width=True):
            st.markdown(
                f'<meta http-equiv="refresh" content="0; url={WIKI_PUBLIC_URL}">',
                unsafe_allow_html=True,
            )
            st.success(f"Открываю [Kirana Wiki]({WIKI_PUBLIC_URL})")
    with col2:
        st.link_button("↗ Открыть в новой вкладке", WIKI_PUBLIC_URL, use_container_width=True)
    st.divider()
    st.caption(
        "API публикации: "
        f"`{config.SERVICES['wiki'].get('api_url', WIKI_PUBLIC_URL + '/api.php')}`",
    )
