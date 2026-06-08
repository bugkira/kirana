"""Dashboard page: system overview and document stats."""

from typing import Any

import streamlit as st

from kirana.app import api_client, config
from kirana.app.ui import cache as ui_cache
from kirana.app.ui import theme

CUSTOM_CSS = theme.CUSTOM_CSS
API_BASE_URL = config.API_BASE_URL

STATUS_EMOJI = {"completed": "✅", "processing": "⏳", "pending": "⏸️", "failed": "❌"}
STATUS_COUNT_KEYS = ("completed", "processing", "pending", "failed")

_SERVICES_CHECK = [
    ("API", "🌐"),
    ("PostgreSQL", "🗄️"),
    ("Celery Worker", "⚙️"),
]


def _service_healthy(name: str) -> bool:
    """Health для карточек: кэш фазы 1 (тот же rerun, что sidebar)."""
    if name == "API":
        return ui_cache.check_api_health()
    if name == "PostgreSQL":
        checks = ui_cache.get_readiness_checks()
        return bool(checks and checks.get("postgres"))
    if name == "Celery Worker":
        return ui_cache.get_celery_worker_status()
    return False


def _render_service_card(name: str, icon: str, *, healthy: bool) -> None:
    css_class = "success-card" if healthy else "warning-card"
    status = "✅ Работает" if healthy else "❌ Недоступен"
    st.markdown(
        f'<div class="{css_class}"><h3>{icon} {name}</h3><p>{status}</p></div>',
        unsafe_allow_html=True,
    )


def _render_doc_stats(stats: dict[str, Any]) -> None:
    total = stats.get("total", 0)
    raw_counts = stats.get("counts", {})
    counts: dict[str, int] = {key: int(raw_counts.get(key, 0)) for key in STATUS_COUNT_KEYS}

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📄 Всего документов", total)
    with col2:
        st.metric("✅ Обработано", counts["completed"], delta=None, delta_color="normal")
    with col3:
        st.metric("⏳ В обработке", counts["processing"], delta=None, delta_color="inverse")
    with col4:
        st.metric("❌ Ошибок", counts["failed"], delta=None, delta_color="inverse")

    if counts["pending"] > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("⏸️ Ожидают", counts["pending"])
        with col2:
            st.warning(
                "⚠️ Документы в статусе 'pending' не обрабатываются. Проверьте Celery worker!",
            )

    if total > 0:
        success_rate = (counts["completed"] / total) * 100
        st.metric("📈 Процент успеха", f"{success_rate:.1f}%")
        st.progress(success_rate / 100)


def _render_recent_doc(doc: dict[str, Any]) -> None:
    status = doc.get("status", "unknown")
    emoji = STATUS_EMOJI.get(status, "❓")
    with st.expander(f"{emoji} {doc.get('original_filename', 'Без имени')}"):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Статус:** {status}")
            st.write(f"**ID:** `{doc.get('source_id')}`")
        with col2:
            st.write(f"**Добавлен:** {doc.get('added_timestamp', 'N/A')}")


def page_dashboard() -> None:
    """Главная страница с общей статистикой системы."""
    st.header("📊 Dashboard - Обзор системы")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.subheader("📚 Статистика документов")
    doc_stats = api_client.get_document_stats()
    if doc_stats.get("_client_error"):
        st.warning(doc_stats["_client_error"])
    else:
        _render_doc_stats(doc_stats)

    st.divider()
    st.subheader("🔧 Статус сервисов")
    col1, col2, col3 = st.columns(3)
    for idx, (name, icon) in enumerate(_SERVICES_CHECK):
        with [col1, col2, col3][idx % 3]:
            healthy = _service_healthy(name)
            _render_service_card(name, icon, healthy=healthy)

    st.divider()
    st.subheader("📄 Последние документы")
    recent_docs = api_client.list_documents(limit=5)
    if recent_docs.get("_client_error"):
        st.warning(recent_docs["_client_error"])
    elif recent_docs.get("documents"):
        for doc in recent_docs["documents"][:5]:
            _render_recent_doc(doc)
    else:
        st.info("Нет обработанных документов")
