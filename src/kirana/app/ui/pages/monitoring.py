"""Monitoring page: service UIs and quick links."""

import streamlit as st

from kirana.app import config, health
from kirana.app.ui import theme

CUSTOM_CSS = theme.CUSTOM_CSS
SERVICES = config.SERVICES
PUBLIC_API_BASE_URL = config.PUBLIC_API_BASE_URL
check_service_health = health.check_service_health


def page_monitoring() -> None:
    """Страница мониторинга с метриками и ссылками на веб-интерфейсы."""
    st.header("🔍 Мониторинг и управление")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        "Эта страница предоставляет доступ к инструментам мониторинга и управления системой Kirana.",
    )
    st.divider()

    st.subheader("🌐 Веб-интерфейсы сервисов")
    st.markdown(
        "Кликните на карточку или кнопку для открытия веб-интерфейса соответствующего сервиса.",
    )
    col1, col2 = st.columns(2)
    for idx, (_service_id, service_info) in enumerate(SERVICES.items()):
        col = col1 if idx % 2 == 0 else col2
        with col:
            is_available = check_service_health(service_info["url"])
            status_indicator = "🟢" if is_available else "🔴"
            status_text = "Доступен" if is_available else "Недоступен"
            st.markdown(
                f"""
            <div class="service-card">
                <h3>{service_info['icon']} {service_info['name']}</h3>
                <p>{status_indicator} {status_text}</p>
                <p><a href="{service_info['url']}" target="_blank" style="color: #667eea; text-decoration: none;">🔗 {service_info['url']}</a></p>
            </div>
            """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.subheader("⚡ Быстрые ссылки")
    quick_links = {
        "API Documentation (Swagger)": f"{PUBLIC_API_BASE_URL}/docs",
        "API Documentation (ReDoc)": f"{PUBLIC_API_BASE_URL}/redoc",
        "Health Check": f"{PUBLIC_API_BASE_URL}/api/v1/health/",
        "Metrics Endpoint": f"{PUBLIC_API_BASE_URL}/metrics/",
    }
    for name, url in quick_links.items():
        st.markdown(f'**{name}** — [🔗 Открыть]({url}){{target="_blank"}}')
