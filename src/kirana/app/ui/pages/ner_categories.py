"""NER categories page: CRUD for NER categories."""

from typing import Any

import streamlit as st

from kirana.app import api_client

# Фильтр: значение в radio -> функция (category -> bool) или None (все)
_FILTER_PREDICATES: dict[str, Any] = {
    "Все": None,
    "Только активные": lambda c: c.get("is_active", False),
    "Только неактивные": lambda c: not c.get("is_active", False),
}


def _apply_filter(categories: list[dict[str, Any]], filter_label: str) -> list[dict[str, Any]]:
    pred = _FILTER_PREDICATES.get(filter_label)
    if pred is None:
        return categories
    return [c for c in categories if pred(c)]


def _render_category_edit_form(category: dict[str, Any]) -> None:  # noqa: PLR0912
    """Форма редактирования одной категории (внутри expander)."""
    category_id = category.get("category_id")
    category_name = category.get("category_name", "N/A")
    description = category.get("description")
    is_active = category.get("is_active", False)
    created_at = category.get("created_at", "N/A")
    updated_at = category.get("updated_at", "N/A")
    status_emoji = "✅" if is_active else "❌"
    status_text = "Активна" if is_active else "Неактивна"

    with (
        st.expander(f"{status_emoji} {category_name} - {status_text}"),
        st.form(f"edit_category_{category_id}"),
    ):
        col1, col2 = st.columns(2)
        with col1:
            st.write("**ID категории:**")
            st.code(str(category_id), language=None)
            st.write("**Название:**")
            st.write(category_name)
            if description:
                st.write("**Описание:**")
                st.write(description)
        with col2:
            st.write("**Статус:**")
            if is_active:
                st.success(status_text)
            else:
                st.warning(status_text)
            st.write("**Создана:**")
            st.write(created_at)
            st.write("**Обновлена:**")
            st.write(updated_at)

        st.markdown("### Редактирование категории")
        edit_name = st.text_input("Название", value=category_name, max_chars=100)
        edit_description = st.text_area("Описание", value=description or "")
        edit_active = st.checkbox("Активна", value=is_active)
        col_edit1, col_edit2 = st.columns(2)
        with col_edit1:
            if st.form_submit_button("💾 Сохранить изменения", use_container_width=True):
                if not edit_name.strip():
                    st.error("Название категории не может быть пустым")
                else:
                    with st.spinner("Сохранение изменений..."):
                        res = api_client.update_ner_category(
                            category_id=str(category_id),
                            category_name=edit_name.strip() if edit_name != category_name else None,
                            description=edit_description.strip()
                            if edit_description != (description or "")
                            else None,
                            is_active=edit_active if edit_active != is_active else None,
                        )
                        if res:
                            st.success("✅ Изменения сохранены!")
                            st.rerun()
        with col_edit2:
            if st.form_submit_button("🗑️ Удалить категорию", use_container_width=True):
                with st.spinner("Удаление категории..."):
                    if api_client.delete_ner_category(str(category_id)):
                        st.success("✅ Категория удалена!")
                        st.rerun()


def page_ner_categories() -> None:
    """Страница управления категориями NER."""
    st.header("⚙️ Управление категориями NER")
    st.info(
        "По умолчанию пайплайн NER использует фиксированный список типов из настроек "
        "(`ner_fixed_entity_types`), а не таблицу в PostgreSQL. "
        "Чтобы воркер подставлял категории из этой страницы, задайте "
        "`ner_use_db_categories=true` в конфигурации API и Celery worker.",
    )
    st.markdown("""
    Настройте категории именованных сущностей для API и будущего режима «типы из БД».
    """)

    categories = api_client.get_ner_categories()

    with st.expander("➕ Создать новую категорию", expanded=False), st.form("create_category_form"):
        col1, col2 = st.columns(2)
        with col1:
            new_name = st.text_input(
                "Название категории *",
                value="",
                help="Например: персонаж, локация, артефакт",
                max_chars=100,
            )
        with col2:
            new_active = st.checkbox("Активна", value=True)
        new_description = st.text_area(
            "Описание (опционально)",
            value="",
            help="Описание категории для справки",
        )
        if st.form_submit_button("Создать категорию", use_container_width=True):
            if not new_name.strip():
                st.error("Пожалуйста, введите название категории")
            else:
                with st.spinner("Создание категории..."):
                    res = api_client.create_ner_category(
                        category_name=new_name.strip(),
                        description=new_description.strip() or None,
                        is_active=new_active,
                    )
                    if res:
                        st.success(f"✅ Категория '{new_name}' успешно создана!")
                        st.rerun()

    st.divider()
    if not categories:
        st.info(
            "📝 Категории NER еще не созданы. Используйте форму выше для создания первой категории.",
        )
        st.divider()
        st.subheader("ℹ️ Как это работает")
        st.markdown("""
    - **По умолчанию (MVP):** типы сущностей для GLiNER задаются в настройках (`ner_fixed_entity_types`), не этой таблицей.
    - **При `ner_use_db_categories=true`:** в пайплайне используются активные категории из БД (этот интерфейс).
    - Категории здесь можно создавать, редактировать и деактивировать независимо от режима пайплайна.
    """)
        return

    st.subheader("📋 Список категорий")
    filter_label = st.radio(
        "Фильтр",
        options=list(_FILTER_PREDICATES),
        horizontal=True,
    )
    filtered = _apply_filter(categories, filter_label)
    if not filtered:
        st.info("Нет категорий, соответствующих выбранному фильтру")
    else:
        for category in filtered:
            _render_category_edit_form(category)

    st.divider()
    st.subheader("ℹ️ Как это работает")
    st.markdown("""
    - **По умолчанию (MVP):** типы сущностей для GLiNER задаются в настройках (`ner_fixed_entity_types`), не этой таблицей.
    - **При `ner_use_db_categories=true`:** в пайплайне используются активные категории из БД (этот интерфейс).
    - Категории здесь можно создавать, редактировать и деактивировать независимо от режима пайплайна.
    """)
