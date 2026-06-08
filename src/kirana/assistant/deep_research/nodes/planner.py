from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, cast

from langchain_core.messages import HumanMessage, SystemMessage

from kirana.assistant.deep_research.audit import (
    DeepResearchAuditConfig,
    audit_write_event,
    audit_write_json_artifact,
    audit_write_text_artifact,
    extract_reasoning_payload,
)
from kirana.assistant.deep_research.schemas import Plan, ResearchState, Task
from kirana.config.settings import settings
from kirana.llm.openai_reasoning_client import chat_completions_with_reasoning
from kirana.rag.deep_research_source_scope import DEEP_RESEARCH_SOURCE_SCOPE

logger = logging.getLogger(__name__)

# Задачи «сформулировать итоговый ответ» — не retrieval; планировщик иногда ошибочно добавляет их с depends_on.
_META_RETRIEVAL_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)(сформулировать|дать|подготовить|собрать|написать).{0,55}(окончательн|итогов|финальн).{0,30}ответ",
    ),
    re.compile(r"(?i)окончательн\w*\s+ответ\s+(пользовател|на\s+вопрос|по\s+запросу)"),
    re.compile(r"(?i)^\s*нет\s+доказательств\s+для\s+задачи\s*:"),
    re.compile(r"(?i)синтез.{0,45}(ответ|итог|пользовател|доклад|резюме)"),
    re.compile(r"(?i)\b(final\s+answer|write\s+the\s+(complete\s+)?answer)\b"),
)


def _task_smells_like_meta_synthesis(task: Task) -> bool:
    text = f"{task.goal}\n{task.done_when}"
    return any(p.search(text) for p in _META_RETRIEVAL_TEXT_PATTERNS)


def _drop_meta_retrieval_tasks(plan: Plan) -> int:
    """Убирает задачи, которые по смыслу финальный синтез, а не поиск по корпусу."""
    before = len(plan.tasks)
    plan.tasks = [t for t in plan.tasks if not _task_smells_like_meta_synthesis(t)]
    return before - len(plan.tasks)


_PLANNER_SYSTEM = (
    "Ты — планировщик для режима deep research по уже проиндексированной художественной прозе. "
    "Каждая строка search_queries уходит в гибридный/семантический поиск по чанкам текста в Elasticsearch "
    "(RAG), а не в интернет и не во внешние справочники. "
    "Твоя задача — разбить запрос пользователя на 1–N задач такого поиска по корпусу, чтобы reader извлёк "
    "цитаты и утверждения из найденных фрагментов. "
    "Верни строго структурированный план.\n\n"
    f"{DEEP_RESEARCH_SOURCE_SCOPE}"
)


def _planner_prompt(
    *,
    query: str,
    max_tasks: int,
    max_total_candidates: int,
    state: ResearchState | None = None,
) -> str:
    base = (
        f"Запрос пользователя:\n{query}\n\n"
        "Сгенерируй план в JSON по схеме Plan.\n"
        f"Ограничения:\n- tasks <= {max_tasks}\n- search_queries для каждой задачи: 1–3 строки\n"
        f"- max_total_candidates (общий): {max_total_candidates}\n\n"
        "Правила:\n"
        "- У каждой задачи обязательно поле goal (краткая цель поиска по тексту). "
        "Если совпадает по смыслу с done_when — можно повторить формулировку done_when.\n"
        "- Не включай в план задачи «сформулировать окончательный/итоговый ответ», «синтез ответа пользователю» — "
        "это делает отдельный этап после поиска; в плане только подзадачи retrieval по тексту книги.\n"
        "- kind только: fact_search | broad_exploration\n"
        "- expected_evidence_type только: quote_required | summary_ok\n"
        "- aspect_ids: список строк-идентификаторов смысловых аспектов, которые закрывает задача. "
        "Если явного аспекта ещё нет, задай короткий латинский/kebab/snake идентификатор по смыслу "
        "(например origin, appearance, constraints, relationship_timeline). Несколько задач могут "
        "ссылаться на один aspect_id.\n"
        "- depends_on: список task_id родительских задач из ЭТОГО же плана. Заполняй только если "
        "формулировка search_queries дочерней задачи обязательно опирается на результат родительской; "
        "иначе оставь пустым [], чтобы задачи могли выполняться параллельно.\n"
        "- done_when: короткий критерий завершения\n"
        "\n"
        "Критично про search_queries (именно retrieval по тексту произведений в индексе):\n"
        "- До LLM-планирования уже выполняется pattern-first поиск по буквальным упоминаниям. "
        "Используй его результат как карту: если кластеры уже закрывают имя/термин, планируй только "
        "пробелы, aliases и смежные сцены, а не повторяй тот же поиск.\n"
        "- Пиши короткие поисковые строки так, как если бы ты искал подстроку или смысловой ряд "
        "внутри романа: имена, топонимы/термины мира, короткие сочетания слов из вопроса, синонимы "
        "и варианты написания, характерные для сюжета.\n"
        "- Запрещено формулировать запросы в стиле веб-поиска или внешней эрудиции: «история термина», "
        "«XIX век», «орфография», «региональная литература», «романы эпохи», «проверка в словаре», "
        "«в поэзии», «термины в науке» и т.п. — таких источников у пайплайна нет.\n"
        "- Запрещено ставить задачи в духе «найти в тексте законы/кодексы/юридические нормы, запрещающие X» — "
        "в корпусе нет отдельного свода законов; ищи сцены и реплики о запрете, лжи, титулах, последствиях — "
        "в формулировках goal/search_queries используй лексику и сущности из художественного мира книги.\n"
        "- goal и done_when тоже описывай как работу с корпусом: «найти в тексте…», "
        "«подобрать фрагменты про…», а не «исследовать распространение во времени/пространстве реального мира».\n"
    )
    if state is not None and (hint := (state.retrieval_filter_hint or "").strip()):
        base += f"\nОграничение поиска (retrieval):\n{hint}\n"
    if state is not None and state.baseline_digest is not None:
        base += (
            "\nBaseline retrieval уже выполнен до deep research. Это контрольная стартовая выдача, "
            "которую нельзя бездумно потерять при синтезе:\n"
            f"{json.dumps(state.baseline_digest.model_dump(mode='json'), ensure_ascii=False)}\n"
        )
    if state is not None and state.aspect_plan is not None and state.aspect_plan.aspects:
        base += (
            "\nТекущий aspect_plan. На replan добавляй поисковые действия прежде всего для аспектов "
            "со status missing/partial; не трать итерации на covered без причины:\n"
            f"{json.dumps(state.aspect_plan.model_dump(mode='json'), ensure_ascii=False)}\n"
        )
    if state is not None and state.search_trajectory:
        base += (
            "\nSearch trajectory: уже выполненные поисковые действия и их результативность. "
            "Не повторяй запросы, которые не дали новых evidence; меняй угол поиска по missing аспекту:\n"
            f"{json.dumps([x.model_dump(mode='json') for x in state.search_trajectory[-30:]], ensure_ascii=False)}\n"
        )
    if state is not None and (state.pattern_hits or state.corpus_clusters or state.research_notebook):
        base += (
            "\nPattern-first corpus search уже выполнен. Это ближе к grep/read по книге: literal patterns, "
            "кластеры упоминаний и прочитанные окна. На replan ищи только то, чего эта карта не покрыла:\n"
            f"{json.dumps({'hits': len(state.pattern_hits), 'clusters': [c.model_dump(mode='json') for c in state.corpus_clusters[:12]], 'notebook': [e.model_dump(mode='json') for e in state.research_notebook[:8]]}, ensure_ascii=False)}\n"
        )
    if state is not None and state.iteration > 0 and state.plan is not None:
        prev_tasks = [
            {"task_id": t.task_id, "goal": t.goal, "status": t.status, "kind": t.kind}
            for t in state.plan.tasks
        ]
        base += (
            "\nЭто перепланирование (iteration > 0). Текущий план — сохрани task_id и цели для задач, "
            "которые остаются; не перевод completed обратно в pending. Добавь только осмысленные новые задачи "
            "с новыми task_id (UUID-строки), если нужно закрыть пробелы.\n"
            f"Текущие задачи:\n{json.dumps(prev_tasks, ensure_ascii=False)}\n"
        )
        if state.verification is not None:
            base += (
                "\nПоследний отчёт верификации:\n"
                f"{json.dumps(state.verification.model_dump(mode='json'), ensure_ascii=False)}\n"
            )
        tried: list[str] = []
        seen_q: set[str] = set()
        for t in state.plan.tasks:
            for raw in t.search_queries:
                q = (raw or "").strip()
                if q and q not in seen_q:
                    seen_q.add(q)
                    tried.append(q)
        if tried:
            base += (
                "\nУже выполнялись такие поисковые строки (Retriever). Не повторяй их дословно. "
                "Если по ним не нашли улик или нужен новый угол — используй другие формулировки: синонимы, "
                "более общие термины, смежные сущности, варианты написания.\n"
                f"{json.dumps(tried, ensure_ascii=False)}\n"
            )
    return base


def _sanitize_plan(plan: Plan) -> Plan:
    """Нормализует план от LLM, чтобы scheduler не зависал из-за неконсистентных depends_on.

    Важно: это не "тихий fix" — вызывающий код должен логировать факт правки (audit/trace),
    иначе это выглядит как странности исполнения.
    """
    dropped_meta = _drop_meta_retrieval_tasks(plan)
    if dropped_meta:
        logger.warning("Planner produced synthesis-shaped tasks; dropped count=%s", dropped_meta)
        note = f"dropped_synthesis_shaped_tasks={dropped_meta}"
        plan.plan_notes = f"{plan.plan_notes}\n{note}" if plan.plan_notes else note

    task_ids = {t.task_id for t in plan.tasks}
    fixed = 0
    dropped: list[dict[str, object]] = []
    for t in plan.tasks:
        if not t.depends_on:
            continue
        before = list(t.depends_on)
        t.depends_on = [dep for dep in t.depends_on if dep in task_ids]
        if t.depends_on != before:
            fixed += 1
            dropped.append({"task_id": t.task_id, "dropped_depends_on": sorted(set(before) - set(t.depends_on))})
    if fixed:
        logger.warning("Planner produced invalid depends_on; sanitized tasks=%d", fixed)
        # Keep a compact note for debugging even without audit enabled.
        note = f"sanitized_invalid_depends_on_tasks={fixed}"
        plan.plan_notes = (f"{plan.plan_notes}\n{note}" if plan.plan_notes else note)
        # Store the dropped edges in a private field inside plan_notes (best-effort, small).
        if dropped:
            plan.plan_notes = f"{plan.plan_notes}\ndropped_depends_on={json.dumps(dropped, ensure_ascii=False)[:1500]}"
    return plan


async def plan_from_state(
    *,
    state: ResearchState,
    llm: Any,
    max_retries: int = 2,
    audit_cfg: DeepResearchAuditConfig | None = None,
    run_id: str | None = None,
) -> Plan:
    query = (state.cleaned_query or state.user_query).strip()
    if not query:
        return Plan(schema_version="v1", tasks=[], plan_notes="empty query")

    prompt = _planner_prompt(
        query=query,
        max_tasks=state.options.max_plan_tasks_total,
        max_total_candidates=state.options.max_total_candidates,
        state=state,
    )

    structured_llm: Any = llm
    use_structured = False
    try:
        if hasattr(llm, "with_structured_output"):
            structured_llm = llm.with_structured_output(Plan)
            use_structured = True
    except (ValueError, TypeError, RuntimeError, OSError) as e:
        logger.warning("Planner: structured output недоступен: %s", e)
        structured_llm = llm
        use_structured = False

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            started = time.monotonic()
            prompt_art = None
            if audit_cfg is not None and run_id is not None:
                prompt_art = audit_write_text_artifact(
                    cfg=audit_cfg,
                    run_id=run_id,
                    name=f"planner.prompt.iter{state.iteration}.attempt{attempt+1}",
                    text=prompt,
                )
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="planner_llm_attempt_begin",
                    payload={
                        "iteration": state.iteration,
                        "attempt": attempt + 1,
                        "use_structured_output": False,
                        "prompt_len": len(prompt),
                        "prompt_artifact": prompt_art,
                    },
                )
            # Use OpenAI SDK directly to preserve gateway message.reasoning fields.
            try:
                enable_thinking = getattr(settings, "deep_research_planner_enable_thinking", None)
                if enable_thinking is None:
                    enable_thinking = bool(getattr(settings, "llm_enable_thinking", False))
                extra_body = (
                    {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": True}}
                    if bool(enable_thinking)
                    else None
                )
                model_override = getattr(llm, "model_name", None) or getattr(llm, "model", None) or None
                r = await chat_completions_with_reasoning(
                    messages=[
                        {"role": "system", "content": _PLANNER_SYSTEM},
                        {"role": "user", "content": prompt + "\nВерни JSON объекта Plan без markdown."},
                    ],
                    model=model_override,
                    temperature=0,
                    timeout_s=float(state.options.planner_timeout_sec or 60),
                    extra_body=extra_body,
                )
                text = r.content or ""
                reasoning_payload = {"reasoning": r.reasoning, "usage": r.usage, "message_keys": sorted(r.message_dict.keys())}
            except Exception:
                out = await llm.ainvoke(
                    [
                        SystemMessage(content=_PLANNER_SYSTEM),
                        HumanMessage(content=prompt + "\nВерни JSON объекта Plan без markdown."),
                    ],
                )
                text = getattr(out, "content", None) or str(out)
                reasoning_payload = extract_reasoning_payload(out)
            if audit_cfg is not None and run_id is not None:
                reasoning_text = (
                    reasoning_payload.get("reasoning")
                    or reasoning_payload.get("reasoning_content")
                    or reasoning_payload.get("thinking")
                    or reasoning_payload.get("thinking_content")
                )
                reasoning_text_art = (
                    audit_write_text_artifact(
                        cfg=audit_cfg,
                        run_id=run_id,
                        name=f"planner.reasoning_text.iter{state.iteration}.attempt{attempt+1}",
                        text=str(reasoning_text),
                    )
                    if isinstance(reasoning_text, str) and reasoning_text.strip()
                    else None
                )
                reasoning_art = (
                    audit_write_json_artifact(
                        cfg=audit_cfg,
                        run_id=run_id,
                        name=f"planner.reasoning.iter{state.iteration}.attempt{attempt+1}",
                        obj=reasoning_payload,
                    )
                    if reasoning_payload
                    else None
                )
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="planner_llm_attempt_end",
                    payload={
                        "iteration": state.iteration,
                        "attempt": attempt + 1,
                        "text_len": len(text),
                        "text_preview": text[:4000],
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                        "reasoning_artifact": reasoning_art,
                        "reasoning_text_artifact": reasoning_text_art,
                        "raw_text_artifact": audit_write_text_artifact(
                            cfg=audit_cfg,
                            run_id=run_id,
                            name=f"planner.raw_text.iter{state.iteration}.attempt{attempt+1}",
                            text=text,
                        ),
                    },
                )
            data = json.loads(text)
            if isinstance(data, dict) and "tasks" not in data:
                # Модели иногда оборачивают план в "Plan" / "plan" — иначе tasks остаётся default=[].
                inner = data.get("Plan") or data.get("plan")
                if isinstance(inner, dict) and "tasks" in inner:
                    data = inner
            return _sanitize_plan(Plan.model_validate(data))
        except (json.JSONDecodeError, ValueError, TypeError, RuntimeError, OSError) as e:
            last_err = e
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="planner_llm_attempt_error",
                    payload={"iteration": state.iteration, "attempt": attempt + 1, "error": str(e)},
                )
            logger.warning("Planner attempt %s failed: %s", attempt + 1, e)
            continue

    # Fallback: structured output, if available. This may lose raw reasoning, but can salvage the plan.
    if use_structured:
        started = time.monotonic()
        raw = await structured_llm.ainvoke(
            [
                SystemMessage(content=_PLANNER_SYSTEM),
                HumanMessage(content=prompt),
            ],
        )
        if audit_cfg is not None and run_id is not None:
            audit_write_event(
                cfg=audit_cfg,
                run_id=run_id,
                event="planner_llm_fallback_structured_end",
                payload={
                    "iteration": state.iteration,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                },
            )
        return _sanitize_plan(cast("Plan", raw))

    if last_err is not None:
        raise last_err
    return Plan(schema_version="v1", tasks=[], plan_notes="planner failed")

