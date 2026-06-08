"""RAG chat page: chat with assistant over documents."""

from typing import Any
from uuid import UUID

import streamlit as st

from kirana.app import api_client, config

SHORT_SOURCE_ID_DISPLAY_LEN = config.SHORT_SOURCE_ID_DISPLAY_LEN


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander("📎 Источники ответа"):
        for idx, src in enumerate(sources, 1):
            if idx > 1:
                st.divider()
            st.markdown(f"**Фрагмент {idx}**")
            st.write(src.get("content", "—"))
            st.markdown("**Технические детали**")
            st.caption(f"chunk_id: {src.get('chunk_id', '—')}")
            if src.get("metadata"):
                st.json(src.get("metadata"))


def _render_chunks_used(chunks_used: list[dict[str, Any]]) -> None:
    if not chunks_used:
        return
    with st.expander("📚 Источники и чанки", expanded=False):
        for idx, c in enumerate(chunks_used, 1):
            if idx > 1:
                st.divider()
            st.markdown(f"**Фрагмент {c.get('id', '')}**")
            st.write(c.get("content", "—"))
            st.caption(f"Источник: {c.get('source', '—')}")


def _render_validation_report(report: dict[str, Any]) -> None:
    if not report:
        return
    with st.expander("✅ Проверка ответа", expanded=False):
        st.write("Ссылки:", report.get("citation_check", "—"))
        st.write("Цитаты:", report.get("quote_check", "—"))
        st.write("Связность:", report.get("consistency_check", "—"))
        if report.get("nli_violations"):
            st.write("Проблемные утверждения:")
            for v in report["nli_violations"]:
                st.write("-", v.get("fragment", v))


def _render_validation_warning(warning: dict[str, Any] | None) -> None:
    if not warning:
        return
    st.warning(warning.get("message", "Ответ может содержать неточности."))
    for place in warning.get("problematic_places", []):
        st.caption(f"• {place}")


def _render_mechanics_fundamentals_block(mf: dict[str, Any] | None) -> None:
    if not mf:
        return
    with st.expander("⚙️ Mechanics fundamentals (structured)", expanded=False):
        st.json(mf)


def _render_geography_fundamentals_block(gf: dict[str, Any] | None) -> None:
    if not gf:
        return
    with st.expander("🗺️ Geography fundamentals (structured)", expanded=False):
        st.json(gf)


def _render_deep_research_timeline(trace_light: list[dict[str, Any]] | None) -> None:
    if not trace_light:
        return
    with st.expander("🧭 Ход исследования (deep research)", expanded=False):
        for step_idx, step in enumerate(trace_light, 1):
            if step_idx > 1:
                st.divider()
            it = step.get("iteration")
            summary = step.get("summary") or ""
            d = step.get("summary_dict") or {}
            title = f"**Итерация {it}**" if it is not None else "**Итерация**"
            if summary:
                title += f" · {summary}"
            st.markdown(title)
            if d:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.caption("next_action")
                    st.write(d.get("next_action", "—"))
                with c2:
                    st.caption("retrieval_grade")
                    st.write(d.get("retrieval_grade", "—"))
                with c3:
                    st.caption("planner_skipped")
                    st.write(d.get("planner_skipped", "—"))
                st.caption("tasks_pending / tasks_total / evidence_count")
                st.write(
                    f"{d.get('tasks_pending', '—')} / {d.get('tasks_total', '—')} / {d.get('evidence_count', '—')}",
                )


def _render_assistant_extras(msg: dict[str, Any]) -> None:
    """Отрисовка блоков «Источники», «Проверка ответа», предупреждения под
    сообщением ассистента."""
    _render_sources(msg.get("sources") or [])
    _render_chunks_used(msg.get("chunks_used") or [])
    if report := msg.get("validation_report"):
        _render_validation_report(report)
    _render_validation_warning(msg.get("validation_warning"))
    _render_deep_research_timeline(msg.get("deep_research_trace_light"))
    _render_mechanics_fundamentals_block(msg.get("mechanics_fundamentals"))
    _render_geography_fundamentals_block(msg.get("geography_fundamentals"))
    if full := msg.get("deep_research_trace"):
        with st.expander("🧪 Deep research trace (full JSON)", expanded=False):
            st.json(full)


def _build_assistant_message(  # noqa: PLR0913
    answer: str,
    sources: list[dict[str, Any]],
    chunks_used: list[dict[str, Any]],
    validation_report: dict[str, Any] | None,
    validation_warning: dict[str, Any] | None,
    deep_research_trace_light: list[dict[str, Any]] | None,
    deep_research_trace: dict[str, Any] | None,
    mechanics_fundamentals: dict[str, Any] | None = None,
    geography_fundamentals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "chunks_used": chunks_used,
        "validation_report": validation_report,
        "validation_warning": validation_warning,
        "deep_research_trace_light": deep_research_trace_light,
        "deep_research_trace": deep_research_trace,
        "mechanics_fundamentals": mechanics_fundamentals,
        "geography_fundamentals": geography_fundamentals,
    }


def page_rag() -> None:  # noqa: C901, PLR0912, PLR0915
    """Страница чата с ассистентом по документам (RAG)."""
    st.header("💬 Чат с ассистентом по документам")
    st.markdown(
        "Задавайте вопросы по обработанным документам. Ответы строятся на основе найденных фрагментов текста. "
        "Выберите документ в списке «Документы» и нажмите «Чат по этому документу», чтобы обсуждать только его.",
    )

    for key, default in (
        ("chat_messages", []),
        ("rag_top_k", 5),
        ("rag_filter_source_id", ""),
        ("rag_mode", "rag"),
        ("rag_deep_research_trace_level", "light"),
        ("rag_deep_research_synthesis", "rag_answer"),
    ):
        if key not in st.session_state:
            st.session_state[key] = default

    sid = (st.session_state.rag_filter_source_id or "").strip()
    if sid:
        short_id = (
            sid[:SHORT_SOURCE_ID_DISPLAY_LEN] + "…"
            if len(sid) > SHORT_SOURCE_ID_DISPLAY_LEN
            else sid
        )
        st.info(f"**Сейчас обсуждаем:** документ `{short_id}`")
        if st.button("Сбросить выбор документа", key="rag_clear_scope"):
            st.session_state.rag_filter_source_id = ""
            if "rag_filter_source_id_input" in st.session_state:
                del st.session_state["rag_filter_source_id_input"]
            st.rerun()
    else:
        st.caption(
            "Поиск по всем документам. Ограничить по одному документу можно в параметрах ниже или из списка «Документы».",
        )

    with st.expander("⚙️ Параметры запроса", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.rag_top_k = st.number_input(
                "Количество источников",
                min_value=1,
                max_value=20,
                value=st.session_state.rag_top_k,
                step=1,
                key="rag_top_k_input",
                help="Сколько фрагментов документов использовать для ответа",
            )
        with col2:
            st.session_state.rag_filter_source_id = st.text_input(
                "Только по документу (source_id)",
                value=st.session_state.rag_filter_source_id,
                key="rag_filter_source_id_input",
                placeholder="Оставьте пустым для поиска по всем",
                help="UUID документа — можно перейти из списка документов кнопкой «Чат по этому документу»",
            )
            if st.session_state.rag_filter_source_id:
                st.caption("Фильтр по документу включён")
        col3, col4 = st.columns(2)
        with col3:
            st.session_state.rag_mode = st.selectbox(
                "Режим",
                options=["rag", "deep_research"],
                index=0 if st.session_state.rag_mode == "rag" else 1,
                help="rag — обычный режим; deep_research — агентный контур поверх RAG",
            )
        with col4:
            if st.session_state.rag_mode == "deep_research":
                st.session_state.rag_deep_research_trace_level = st.selectbox(
                    "Trace",
                    options=["light", "full", "none"],
                    index={"light": 0, "full": 1, "none": 2}.get(
                        st.session_state.rag_deep_research_trace_level,
                        0,
                    ),
                    help="light — компактный таймлайн, full — полный JSON state (dev), none — без trace",
                )
            else:
                st.session_state.rag_deep_research_trace_level = "none"
        if st.session_state.rag_mode == "deep_research":
            _synth_options = ("rag_answer", "mechanics_fundamentals", "geography_fundamentals")
            _cur = st.session_state.rag_deep_research_synthesis
            _synth_index = _synth_options.index(_cur) if _cur in _synth_options else 0
            st.session_state.rag_deep_research_synthesis = st.selectbox(
                "Синтез (deep research)",
                options=list(_synth_options),
                index=_synth_index,
                help=(
                    "rag_answer — обычный ответ; mechanics_fundamentals — ось мира; "
                    "geography_fundamentals — география и макро-местность по финальным чанкам"
                ),
                key="rag_deep_research_synthesis_select",
            )

    completed_check = api_client.list_documents(limit=50, status_filter="completed")
    if not completed_check.get("_client_error") and not completed_check.get("documents"):
        st.info(
            "Пока нет документов со статусом **completed**. Обработайте FB2 на странице "
            "**Обработка**, дождитесь завершения, затем возвращайтесь в чат. "
            "Список и статусы: страница **Документы**.",
        )

    for msg in st.session_state.chat_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant":
                _render_assistant_extras(msg)

    if prompt := st.chat_input("Задайте вопрос по документам..."):
        if not prompt.strip():
            st.warning("Введите текст вопроса")
            st.rerun()

        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        sid = (st.session_state.rag_filter_source_id or "").strip()
        filter_metadata = None
        if sid:
            try:
                UUID(sid)
                filter_metadata = {"source_id": sid}
            except ValueError:
                st.error("Неверный формат UUID в фильтре по документу")
                st.session_state.chat_messages.pop()
                st.rerun()

        full_messages = [
            {"role": m["role"], "content": m["content"]} for m in st.session_state.chat_messages
        ]
        dr_opts: dict[str, Any] | None = None
        if st.session_state.rag_mode == "deep_research":
            dr_opts = {"synthesis": st.session_state.rag_deep_research_synthesis}

        with st.chat_message("assistant"), st.spinner("Ищу по документам и формирую ответ..."):
            result = api_client.rag_query(
                messages=full_messages,
                top_k=st.session_state.rag_top_k,
                filter_metadata=filter_metadata,
                mode=st.session_state.rag_mode,
                deep_research_trace_level=st.session_state.rag_deep_research_trace_level,
                deep_research_options=dr_opts,
            )

        if result and result.get("_client_error"):
            err = result["_client_error"]
            st.error(err)
            st.session_state.chat_messages.append(
                _build_assistant_message(
                    f"Ошибка API: {err}",
                    [],
                    [],
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
            )
        elif result:
            answer = result.get("answer", "Нет ответа.")
            st.markdown(answer)
            sources = result.get("sources", [])
            chunks_used = result.get("chunks_used") or []
            if answer and not sources and not chunks_used:
                st.caption(
                    "В ответе нет привязки к чанкам: возможно, мало релевантных фрагментов в индексе "
                    "или документ ещё не проиндексирован.",
                )
            validation_report = result.get("validation_report")
            validation_warning = result.get("validation_warning")
            trace_light = result.get("deep_research_trace_light")
            trace_full = result.get("deep_research_trace")
            mechanics_mf = result.get("mechanics_fundamentals")
            geography_gf = result.get("geography_fundamentals")
            _render_sources(sources)
            _render_chunks_used(chunks_used)
            if validation_report:
                _render_validation_report(validation_report)
            _render_validation_warning(validation_warning)
            _render_deep_research_timeline(trace_light)
            _render_mechanics_fundamentals_block(mechanics_mf)
            _render_geography_fundamentals_block(geography_gf)
            if trace_full:
                with st.expander("🧪 Deep research trace (full JSON)", expanded=False):
                    st.json(trace_full)
            st.session_state.chat_messages.append(
                _build_assistant_message(
                    answer,
                    sources,
                    chunks_used,
                    validation_report,
                    validation_warning,
                    trace_light,
                    trace_full,
                    mechanics_mf,
                    geography_gf,
                ),
            )
        else:
            err = "Не удалось получить ответ (пустой ответ API)."
            st.error(err)
            st.session_state.chat_messages.append(
                _build_assistant_message(err, [], [], None, None, None, None, None),
            )
        st.rerun()

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🗑️ Очистить историю чата", use_container_width=True, key="rag_clear"):
            st.session_state.chat_messages = []
            st.rerun()
    with col2:
        if st.button("🔄 Обновить", use_container_width=True, key="rag_refresh"):
            st.rerun()
