from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID, uuid4

from langchain_core.documents import Document

from kirana.assistant.deep_research.audit import (
    DeepResearchAuditConfig,
    audit_write_event,
    audit_write_json_artifact,
    audit_write_snapshot,
    audit_write_text_artifact,
    extract_reasoning_payload,
)
from kirana.assistant.deep_research.dag import (
    blocked_pending_reasons,
    build_task_index,
    invalidate_retrieval_cache_if_queries_changed,
    normalize_search_query,
    partition_pending,
    plan_snapshots_to_dot,
    plan_snapshots_to_graph_json,
    plan_to_dot,
    plan_to_graph_json,
    topological_sort_tasks,
)
from kirana.assistant.deep_research.nodes.planner import plan_from_state
from kirana.assistant.deep_research.nodes.quote_gate import apply_quote_gate
from kirana.assistant.deep_research.nodes.reader import read_evidence_for_task
from kirana.assistant.deep_research.nodes.research_controller import decide_next_research_step
from kirana.assistant.deep_research.nodes.verifier import verify_state
from kirana.assistant.deep_research.schemas import (
    AspectItem,
    AspectPlan,
    BaselineDigest,
    DeepResearchModeOptions,
    DeepResearchValueReport,
    EvidenceItem,
    NextAction,
    Plan,
    ResearchState,
    RetrievalResult,
    RetrievedChunk,
    SearchTrajectoryItem,
    SupportItem,
    Task,
    VerificationReport,
)
from kirana.assistant.deep_research.tools.pattern_search import (
    build_pattern_research_notebook,
    cluster_hits,
    read_cluster_windows,
    search_patterns,
)
from kirana.config.settings import settings
from kirana.llm.openai_reasoning_client import chat_completions_with_reasoning
from kirana.rag.chain import (
    _build_llm_messages,  # type: ignore[import-untyped]
    _validate_and_refine,  # type: ignore[import-untyped]
    build_chunks_used,
    build_numbered_context,
    retrieve_enriched_documents,
)
from kirana.rag.prompts import RAG_DEEP_RESEARCH_SYNTHESIS_APPEND, RAG_SYSTEM_PROMPT
from kirana.world_model.geography_fundamentals import synthesize_geography_fundamentals
from kirana.world_model.mechanics_fundamentals import synthesize_mechanics_fundamentals
from kirana.world_model.piles import PileEntry

PlannerFn = Callable[[ResearchState], Awaitable[Plan]]
ReaderFn = Callable[[ResearchState], Awaitable[list[EvidenceItem]]]
VerifierFn = Callable[[ResearchState, float], Awaitable[VerificationReport]]
REPLAN_QUERY_PREVIEW_CHARS = 400
REPLAN_GOAL_MAX_CHARS = 2000
ADAPTIVE_RESEARCH_ROUNDS = 2
ADAPTIVE_READ_CLUSTERS_PER_ROUND = 6


def _audit_export_plan_dag_artifacts(
    *,
    audit_cfg: DeepResearchAuditConfig,
    run_id: str,
    plan: Plan | None,
    tag: str,
    iteration: int | None,
) -> None:
    """Graphviz DOT и JSON структуры плана (DAG ``depends_on``) для отчётов и отладки."""
    if not audit_cfg.enabled:
        return
    title_bits = [f"run={run_id}", f"snapshot={tag}"]
    if iteration is not None:
        title_bits.append(f"iter={iteration}")
    safe_tag = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in tag).strip("_") or "plan"
    footnote: str | None = None
    if safe_tag.startswith("iter"):
        footnote = (
            "Снимок на конце итерации: рёбра — только depends_on; цвет — статус задачи на этом шаге. "
            "У листьев жёлтый pending нормален: исполнение идёт в следующих итерациях (см. plan_dag_iterNN+1…)."
        )
    elif safe_tag == "final":
        footnote = (
            "Финальный план при выходе из цикла; часть узлов может остаться pending при stop_partial или лимите времени."
        )
    dot = plan_to_dot(
        plan,
        graph_id=f"dr_plan_{safe_tag}",
        title=", ".join(title_bits),
        footnote=footnote,
    )
    audit_write_text_artifact(
        cfg=audit_cfg,
        run_id=run_id,
        name=f"plan_dag_{safe_tag}",
        text=dot,
        extension="dot",
    )
    audit_write_json_artifact(
        cfg=audit_cfg,
        run_id=run_id,
        name=f"plan_graph_{safe_tag}",
        obj=plan_to_graph_json(plan),
    )


def _plan_json_equal(a: Plan | None, b: Plan | None) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    return a.model_dump(mode="json") == b.model_dump(mode="json")


def _audit_export_merged_plan_dag_artifacts(
    *,
    audit_cfg: DeepResearchAuditConfig,
    run_id: str,
    snapshots: list[tuple[str, int | None, Plan | None]],
) -> None:
    """Один DOT/JSON со всеми снимками плана по итерациям (кластеры), если аудит включён."""
    if not audit_cfg.enabled:
        return
    nonempty = [(tag, it, p) for tag, it, p in snapshots if p is not None and p.tasks]
    if not nonempty:
        return
    footnote = (
        "Каждый блок — полный DAG плана (рёбра depends_on) на конце снимка; сверху вниз — порядок итераций. "
        "Префиксы id (tag__task_id) разделяют одну и ту же строку task_id на разных шагах. "
        "После replan план может быть заменён целиком (другие task_id и число задач) — это не «рост» одного графа. "
        "Внутри полосы слой — по длине пути от корней; несколько корней (пустой depends_on) дают параллель в одном слое. "
        "Рендер merged DOT: neato -n2 -Tpng (не dot)."
    )
    dot = plan_snapshots_to_dot(
        nonempty,
        graph_id="dr_plan_merged",
        title=f"run={run_id}, snapshots={len(nonempty)}",
        footnote=footnote,
    )
    audit_write_text_artifact(
        cfg=audit_cfg,
        run_id=run_id,
        name="plan_dag_merged",
        text=dot,
        extension="dot",
    )
    audit_write_json_artifact(
        cfg=audit_cfg,
        run_id=run_id,
        name="plan_graph_merged",
        obj=plan_snapshots_to_graph_json(nonempty),
    )


class _DrSynthesisPostprocessConfig:
    """Включает self-refine при валидации только для синтеза DR (глобально refine может быть выключен)."""

    __slots__ = ("_base",)

    def __init__(self, base: Any) -> None:
        self._base = base

    def __getattr__(self, name: str) -> Any:
        if name == "rag_enable_self_refine":
            return True
        if name == "rag_max_refine_attempts":
            return max(2, int(getattr(self._base, "rag_max_refine_attempts", 1) or 1))
        if name == "rag_validate_quotes":
            # DR отвечает синтезом по исследовательской памяти; дословные микрокавычки не должны валить ответ.
            return False
        return getattr(self._base, name)


def _retrieval_filter_hint_from_metadata(filter_metadata: dict[str, Any] | None) -> str | None:
    if not filter_metadata:
        return None
    scope_bits: list[str] = []
    if filter_metadata.get("source_id") is not None:
        scope_bits.append(
            "действует filter_metadata.source_id — все search_queries должны находить "
            "доказательства только внутри этого источника (одна книга/документ), без опоры на внешний мир; "
            "нет интернета, кодексов, монографий — только чанки художественного текста этого источника в индексе.",
        )
    if filter_metadata.get("processed_doc_id") is not None:
        scope_bits.append(
            "действует filter_metadata.processed_doc_id — корпус сужен до этого обработанного документа "
            "(поиск только по его тексту в индексе, не по внешним базам и не по сети).",
        )
    return " ".join(scope_bits) if scope_bits else None


def _collect_normalized_queries(plan: Plan | None) -> set[str]:
    if not plan:
        return set()
    out: set[str] = set()
    for t in plan.tasks:
        for raw in t.search_queries:
            nq = normalize_search_query(raw)
            if nq:
                out.add(nq)
    return out


def _append_tasks_from_replan_suggestions(state: ResearchState) -> int:
    """Детерминированно добавить задачи из pending_replan_suggestions; очищает список."""
    if not state.pending_replan_suggestions or state.plan is None:
        state.pending_replan_suggestions = []
        return 0
    existing = _collect_normalized_queries(state.plan)
    added = 0
    for sug in state.pending_replan_suggestions:
        raw = (sug.suggested_query or state.user_query or "").strip()
        if not raw:
            continue
        nq = normalize_search_query(raw)
        if not nq or nq in existing:
            continue
        existing.add(nq)
        tid = str(uuid4())
        # reason верификатора («Нет доказательств для задачи: …») — для аудита; goal задачи retrieval
        # должен описывать поиск по корпусу, а не дублировать служебную строку.
        q_preview = (
            raw
            if len(raw) <= REPLAN_QUERY_PREVIEW_CHARS
            else f"{raw[: REPLAN_QUERY_PREVIEW_CHARS - 3]}…"
        )
        goal = f"Уточняющий поиск по тексту: {q_preview}".strip()
        if len(goal) > REPLAN_GOAL_MAX_CHARS:
            goal = f"{goal[: REPLAN_GOAL_MAX_CHARS - 3]}…"
        state.plan.tasks.append(
            Task(
                task_id=tid,
                kind=sug.suggested_kind,
                goal=goal,
                search_queries=[raw],
                depends_on=[],
                aspect_ids=list(sug.aspect_ids),
                priority=0,
                expected_evidence_type=sug.expected_evidence_type,
                done_when="Найдены релевантные фрагменты в корпусе.",
                status="pending",
            ),
        )
        added += 1
    state.pending_replan_suggestions = []
    return added


def _apply_covered_task_statuses(state: ResearchState) -> None:
    if not state.plan or not state.verification:
        return
    covered = set(state.verification.covered_task_ids)
    for t in state.plan.tasks:
        if t.task_id in covered:
            t.status = "completed"


def _append_iteration_trace(
    state: ResearchState,
    *,
    iteration: int,
    skip_planner: bool,
) -> None:
    ver = state.verification.model_dump(mode="json") if state.verification else None
    n_tasks = len(state.plan.tasks) if state.plan else 0
    n_pending = sum(1 for t in state.plan.tasks if t.status == "pending") if state.plan else 0
    eligible, blocked = partition_pending(state.plan)
    blocked_reasons = blocked_pending_reasons(state.plan)
    summary = (
        f"iter={iteration} tasks={n_tasks} pending={n_pending} "
        f"eligible={len(eligible)} blocked={len(blocked)} "
        f"evidence={len(state.scratchpad)} "
        f"action={state.verification.next_action if state.verification else None} "
        f"grade={state.verification.retrieval_grade if state.verification else None} "
        f"planner_skipped={skip_planner}"
    )
    state.trace.append(
        {
            "summary": summary,
            "summary_dict": {
                "iteration": iteration,
                "tasks_total": n_tasks,
                "tasks_pending": n_pending,
                "tasks_eligible": len(eligible),
                "tasks_blocked": len(blocked),
                "evidence_count": len(state.scratchpad),
                "next_action": state.verification.next_action if state.verification else None,
                "retrieval_grade": state.verification.retrieval_grade if state.verification else None,
                "planner_skipped": skip_planner,
                "baseline_chunks": len(state.baseline_digest.chunk_ids) if state.baseline_digest else 0,
                "aspects_total": len(state.aspect_plan.aspects) if state.aspect_plan else 0,
                "aspects_missing": (
                    len([a for a in state.aspect_plan.aspects if a.status == "missing"])
                    if state.aspect_plan
                    else 0
                ),
                "no_added_value": state.value_report.no_added_value if state.value_report else None,
            },
            "iteration": iteration,
            "plan_tasks": [t.model_dump(mode="json") for t in (state.plan.tasks if state.plan else [])],
            "aspect_plan": state.aspect_plan.model_dump(mode="json") if state.aspect_plan else None,
            "baseline_digest": state.baseline_digest.model_dump(mode="json") if state.baseline_digest else None,
            "value_report": state.value_report.model_dump(mode="json") if state.value_report else None,
            "pattern_summary": {
                "hits": len(state.pattern_hits),
                "clusters": len(state.corpus_clusters),
                "notebook_entries": len(state.research_notebook),
            },
            "blocked_pending_reasons": blocked_reasons,
            "retrieval_cache_keys": sorted(state.retrieval_cache.keys()),
            "scratchpad_size": len(state.scratchpad),
            "verification": ver,
            "final_context_chunk_ids": [str(x) for x in state.final_context_chunk_ids],
            "timings_ms": dict(state.timings_ms),
            "retrieval_query_timings": list(state.retrieval_query_timings),
            "reader_task_timings": list(state.reader_task_timings),
        },
    )


def _safe_aspect_id(text: str, fallback: str) -> str:
    raw = normalize_search_query(text).replace(" ", "_")
    safe = "".join(ch for ch in raw if ch.isalnum() or ch == "_").strip("_")
    return (safe[:48] or fallback).lower()


def _ensure_aspect_plan_from_tasks(state: ResearchState) -> None:
    """Создаёт/дополняет aspect_plan из задач, если LLM-планировщик не вернул явные аспекты."""
    if state.plan is None:
        return

    existing: dict[str, AspectItem] = {}
    if state.aspect_plan is not None:
        existing = {a.aspect_id: a for a in state.aspect_plan.aspects}

    for idx, task in enumerate(state.plan.tasks, start=1):
        if task.aspect_ids:
            for aspect_id in task.aspect_ids:
                if aspect_id not in existing:
                    existing[aspect_id] = AspectItem(
                        aspect_id=aspect_id,
                        question=task.goal,
                        search_hints=list(task.search_queries),
                        importance="medium",
                    )
            continue

        aspect_id = _safe_aspect_id(task.goal or task.task_id, f"aspect_{idx}")
        task.aspect_ids = [aspect_id]
        if aspect_id not in existing:
            existing[aspect_id] = AspectItem(
                aspect_id=aspect_id,
                question=task.goal,
                search_hints=list(task.search_queries),
                importance="medium",
            )

    state.aspect_plan = AspectPlan(aspects=list(existing.values()), notes="derived_from_plan_tasks")


async def _collect_baseline_digest(
    *,
    state: ResearchState,
    rag_chain: Any,
    filter_metadata: dict[str, Any] | None,
    top_k: int,
    expander_deps: dict[str, Any] | None,
    hierarchical_context_deps: dict[str, Any] | None,
) -> BaselineDigest:
    """Дешёвый baseline retrieval-only: контрольная стартовая выдача без LLM generation."""
    query = (state.cleaned_query or state.user_query).strip()
    started = time.monotonic()
    try:
        docs, _dbg = await retrieve_enriched_documents(
            base_query=query,
            retriever=rag_chain.retriever,
            llm=rag_chain.llm,
            postprocess_config=getattr(rag_chain, "_postprocess_config", None),
            filter_metadata=filter_metadata,
            top_k=top_k,
            expander_deps=expander_deps,
            hierarchical_context_deps=hierarchical_context_deps,
            use_hierarchical=False,
            max_query_variants=state.options.max_query_variants_per_task,
        )
    except Exception as e:  # noqa: BLE001
        return BaselineDigest(
            query=query,
            retrieved_count=0,
            status="retrieval_error",
            latency_ms=int((time.monotonic() - started) * 1000),
            notes=str(e)[:500],
        )

    chunk_ids: list[UUID] = []
    seen: set[UUID] = set()
    for d in docs:
        meta = getattr(d, "metadata", {}) or {}
        cid_raw = meta.get("chunk_id") or (meta.get("chunk_ids") or [None])[0]
        try:
            cid = UUID(str(cid_raw))
        except (TypeError, ValueError):
            continue
        if cid in seen:
            continue
        seen.add(cid)
        chunk_ids.append(cid)

    return BaselineDigest(
        query=query,
        chunk_ids=chunk_ids,
        retrieved_count=len(docs),
        latency_ms=int((time.monotonic() - started) * 1000),
    )


def _build_value_report(state: ResearchState) -> DeepResearchValueReport:
    baseline_ids = list(state.baseline_digest.chunk_ids) if state.baseline_digest else []
    final_ids = list(state.final_context_chunk_ids)
    covered = [a.aspect_id for a in state.aspect_plan.aspects if a.status == "covered"] if state.aspect_plan else []
    missing = [a.aspect_id for a in state.aspect_plan.aspects if a.status == "missing"] if state.aspect_plan else []
    final_set = set(final_ids)
    lost_baseline = [cid for cid in baseline_ids if cid not in final_set]
    new_claims_count = len(state.scratchpad)
    no_added_value = bool(baseline_ids) and not covered and new_claims_count == 0
    notes = None
    if no_added_value:
        notes = "Deep Research не добавил проверяемых claims сверх baseline retrieval."
    elif lost_baseline:
        notes = "Часть baseline chunks не попала в финальный контекст; они добавляются как страховка."
    return DeepResearchValueReport(
        baseline_chunk_ids=baseline_ids,
        final_chunk_ids=final_ids,
        covered_aspect_ids=covered,
        missing_aspect_ids=missing,
        new_claims_count=new_claims_count,
        lost_baseline_chunk_ids=lost_baseline,
        no_added_value=no_added_value,
        notes=notes,
    )


def _apply_baseline_context_safety(state: ResearchState) -> None:
    """Не даём DR отдать контекст явно беднее baseline retrieval-only."""
    if state.baseline_digest is None or not state.baseline_digest.chunk_ids:
        return
    existing = set(state.final_context_chunk_ids)
    if not state.final_context_chunk_ids or (state.value_report and state.value_report.lost_baseline_chunk_ids):
        for cid in state.baseline_digest.chunk_ids:
            if cid not in existing:
                state.final_context_chunk_ids.append(cid)
                existing.add(cid)


def _apply_notebook_context_safety(state: ResearchState) -> None:
    existing = set(state.final_context_chunk_ids)
    for entry in state.research_notebook:
        for cid in entry.chunk_ids[:3]:
            if cid in existing:
                continue
            state.final_context_chunk_ids.append(cid)
            existing.add(cid)


def _pattern_first_is_sufficient(state: ResearchState) -> bool:
    """Остановка теперь опирается на controller, а не только на количество найденных кластеров."""
    if state.research_decisions:
        return bool(state.research_decisions[-1].is_sufficient)
    if not state.research_notebook:
        return False
    return False


def _merge_pattern_hits(existing: list[Any], new_hits: list[Any]) -> list[Any]:
    seen = {(hit.pattern.casefold().replace("ё", "е"), hit.chunk_id) for hit in existing}
    merged = list(existing)
    for hit in new_hits:
        key = (hit.pattern.casefold().replace("ё", "е"), hit.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        merged.append(hit)
    return merged


def _clusters_to_read(state: ResearchState) -> list[Any]:
    read_hit_ids = {cid for entry in state.research_notebook for cid in entry.chunk_ids}
    out = []
    for cluster in state.corpus_clusters:
        if cluster.read and cluster.window_chunk_ids:
            continue
        if cluster.hit_chunk_ids and all(cid in read_hit_ids for cid in cluster.hit_chunk_ids):
            continue
        out.append(cluster)
    return out[:ADAPTIVE_READ_CLUSTERS_PER_ROUND]


async def _run_pattern_first_phase(
    *,
    state: ResearchState,
    es_client: Any,
    chunk_repo: Any | None,
    llm: Any | None,
    filter_metadata: dict[str, Any] | None,
    audit_cfg: DeepResearchAuditConfig | None,
    run_id: str | None,
) -> None:
    started = time.monotonic()
    try:
        hints: list[str] = []
        if state.aspect_plan is not None:
            for aspect in state.aspect_plan.aspects:
                hints.extend(aspect.search_hints)
        hits, clusters, entries = await build_pattern_research_notebook(
            query=state.cleaned_query or state.user_query,
            es_client=es_client,
            chunk_repo=chunk_repo,
            filter_metadata=filter_metadata,
            extra_hints=hints,
        )
    except Exception as e:  # noqa: BLE001
        state.errors.append({"kind": "pattern_first_error", "error": str(e)[:500]})
        if audit_cfg is not None and run_id is not None:
            audit_write_event(
                cfg=audit_cfg,
                run_id=run_id,
                event="pattern_first_error",
                payload={"error": str(e)[:500]},
            )
        return
    state.pattern_hits = hits
    state.corpus_clusters = clusters
    state.research_notebook = entries
    for round_index in range(ADAPTIVE_RESEARCH_ROUNDS):
        decision = await decide_next_research_step(state=state, llm=llm, round_index=round_index)
        state.research_decisions.append(decision)
        if decision.is_sufficient or not decision.next_patterns:
            break
        new_hits = await search_patterns(
            es_client=es_client,
            patterns=decision.next_patterns,
            filter_metadata=filter_metadata,
        )
        if not new_hits:
            continue
        state.pattern_hits = _merge_pattern_hits(state.pattern_hits, new_hits)
        state.corpus_clusters = cluster_hits(state.pattern_hits)
        new_entries = await read_cluster_windows(
            clusters=_clusters_to_read(state),
            chunk_repo=chunk_repo,
            es_client=es_client,
        )
        existing_entry_ids = {entry.entry_id for entry in state.research_notebook}
        state.research_notebook.extend(entry for entry in new_entries if entry.entry_id not in existing_entry_ids)
    state.timings_ms["pattern_first_ms"] = int((time.monotonic() - started) * 1000)
    if audit_cfg is not None and run_id is not None:
        audit_write_event(
            cfg=audit_cfg,
            run_id=run_id,
            event="pattern_first_end",
            payload={
                "patterns": sorted({h.pattern for h in hits}),
                "hits": len(hits),
                "clusters": len(clusters),
                "notebook_entries": len(entries),
                "adaptive_rounds": len(state.research_decisions),
                "last_understanding": (
                    state.research_decisions[-1].understanding if state.research_decisions else None
                ),
                "elapsed_ms": state.timings_ms["pattern_first_ms"],
            },
        )


def _research_memory_text(state: ResearchState) -> str:
    if not state.scratchpad and not state.aspect_plan and not state.value_report and not state.research_notebook:
        return ""
    aspect_name = {a.aspect_id: a.question for a in state.aspect_plan.aspects} if state.aspect_plan else {}
    lines: list[str] = ["Исследовательская память Deep Research (используй как карту, но факты подтверждай только фрагментами ниже):"]
    if state.aspect_plan:
        lines.append("Аспекты:")
        lines.extend(
            f"- {a.aspect_id}: {a.question} [{a.status}, importance={a.importance}]"
            for a in state.aspect_plan.aspects
        )
    if state.scratchpad:
        lines.append("Проверяемые утверждения:")
        for ev in state.scratchpad[:80]:
            labels = ", ".join(aspect_name.get(aid, aid) for aid in ev.aspect_ids) or "без аспекта"
            chunks = ", ".join(str(s.chunk_id) for s in ev.supports[:3])
            lines.append(f"- ({labels}) {ev.claim} [chunk_ids: {chunks}]")
    if state.research_notebook:
        lines.append("Pattern-first кластеры:")
        for entry in state.research_notebook[:12]:
            chunks = ", ".join(str(cid) for cid in entry.chunk_ids[:5])
            patterns = ", ".join(entry.patterns)
            excerpt = (entry.text_excerpt or "").replace("\n", " ")[:500]
            lines.append(f"- {entry.title}; patterns={patterns}; chunk_ids={chunks}; excerpt={excerpt}")
    if state.value_report and state.value_report.missing_aspect_ids:
        lines.append("Ограничение: часть аспектов осталась непокрытой; не подавай частичный ответ как полный.")
    return "\n".join(lines)


def _build_synthesis_query(user_query: str, state: ResearchState) -> str:
    memory = _research_memory_text(state).strip()
    if not memory:
        return user_query
    return (
        f"Исходный вопрос пользователя:\n{user_query}\n\n"
        f"{memory}\n\n"
        "Сформулируй ответ на исходный вопрос. Не описывай процесс поиска. "
        "Если указаны непокрытые аспекты, коротко обозначь ограничение ответа."
    )


class DeepResearchOrchestrator:
    def __init__(  # noqa: PLR0913
        self,
        *,
        rag_chain: Any,
        es_client: Any,
        options: DeepResearchModeOptions | None = None,
        planner_llm: Any | None = None,
        reader_llm: Any | None = None,
        synthesis_llm: Any | None = None,
        planner: PlannerFn | None = None,
        reader: ReaderFn | None = None,
        verifier: VerifierFn | None = None,
        expander_deps: dict[str, Any] | None = None,
        hierarchical_context_deps: dict[str, Any] | None = None,
    ) -> None:
        self._rag_chain = rag_chain
        self._es_client = es_client
        self._expander_deps = expander_deps
        self._hierarchical_context_deps = hierarchical_context_deps
        self._options = options or DeepResearchModeOptions()
        # Allow role-specific LLMs (planner/reader/synthesis). Defaults to rag_chain.llm.
        base_llm = getattr(self._rag_chain, "llm", None)
        self._planner_llm = planner_llm or base_llm
        self._reader_llm = reader_llm or base_llm
        self._synthesis_llm = synthesis_llm or base_llm
        self._audit_cfg: DeepResearchAuditConfig | None = None
        self._run_id: str | None = None
        if planner is not None:
            self._planner = planner
        else:
            self._planner = lambda state: plan_from_state(
                state=state,
                llm=self._planner_llm,
                audit_cfg=self._audit_cfg,
                run_id=self._run_id,
            )
        if reader is not None:
            self._reader = reader
        else:
            self._reader = lambda state: _real_reader(
                state=state,
                llm=self._reader_llm,
                es_client=self._es_client,
                postprocess_config=getattr(self._rag_chain, "_postprocess_config", None),
                audit_cfg=self._audit_cfg,
                run_id=self._run_id,
            )
        self._verifier = verifier or _real_verifier

    async def _run_single_iteration(
        self,
        *,
        state: ResearchState,
        start: float,
        iteration: int,
        filter_metadata: dict[str, Any] | None,
        top_k: int,
        debug: bool,
    ) -> bool:
        skip_planner = False
        if state.pending_replan_suggestions:
            n_merged = _append_tasks_from_replan_suggestions(state)
            skip_planner = n_merged > 0

        # Пустой replan без новых задач: типичный случай — остались только pending, заблокированные
        # depends_on; повторный LLM-планировщик перезапишет план и сбросит статусы. Сохраняем план.
        if (
            not skip_planner
            and state.plan is not None
            and iteration > 0
            and state.verification is not None
            and state.verification.next_action == "replan"
            and not state.verification.replan_suggestions
        ):
            skip_planner = True

        old_plan = state.plan
        if (not skip_planner) or state.plan is None:
            try:
                stage_started = time.monotonic()
                if self._options.planner_timeout_sec is None:
                    state.plan = await self._planner(state)
                else:
                    state.plan = await asyncio.wait_for(
                        self._planner(state),
                        timeout=float(self._options.planner_timeout_sec),
                    )
                if self._audit_cfg is not None and self._run_id is not None:
                    audit_write_event(
                        cfg=self._audit_cfg,
                        run_id=self._run_id,
                        event="stage_end",
                        payload={
                            "iteration": iteration,
                            "stage": "planner",
                            "elapsed_ms": int((time.monotonic() - stage_started) * 1000),
                            "skipped": skip_planner,
                        },
                    )
            except (TimeoutError, asyncio.TimeoutError):
                state.status = "partial"
                state.errors.append(
                    {
                        "kind": "stage_timeout",
                        "iteration": iteration,
                        "stage": "planner",
                        "timeout_sec": self._options.planner_timeout_sec,
                    },
                )
                state.verification = VerificationReport(
                    iteration=iteration,
                    evidence_sufficiency=False,
                    retrieval_grade="ambiguous",
                    next_action="stop_partial",
                )
                return True
            finally:
                state.timings_ms["planner_ms"] = int((time.monotonic() - stage_started) * 1000)

        if old_plan is not None and state.plan is not None:
            invalidate_retrieval_cache_if_queries_changed(state, old_plan, state.plan)
        _ensure_aspect_plan_from_tasks(state)

        stage_started = time.monotonic()
        await _run_executor(
            state=state,
            retriever=self._rag_chain.retriever,
            llm=self._rag_chain.llm,
            postprocess_config=getattr(self._rag_chain, "_postprocess_config", None),
            expander_deps=self._expander_deps,
            hierarchical_context_deps=self._hierarchical_context_deps,
            filter_metadata=filter_metadata,
            top_k=top_k,
            max_total_candidates=self._options.max_total_candidates,
            max_parallel=self._options.max_parallel_searches,
            started_at_monotonic=start,
            audit_cfg=self._audit_cfg,
            run_id=self._run_id,
        )
        state.timings_ms["retrieval_ms"] = int((time.monotonic() - stage_started) * 1000)
        if self._audit_cfg is not None and self._run_id is not None:
            audit_write_event(
                cfg=self._audit_cfg,
                run_id=self._run_id,
                event="stage_end",
                payload={
                    "iteration": iteration,
                    "stage": "retrieval",
                    "elapsed_ms": int((time.monotonic() - stage_started) * 1000),
                    "eligible_tasks": len(partition_pending(state.plan)[0]) if state.plan else 0,
                },
            )

        try:
            stage_started = time.monotonic()
            # Важно: reader_timeout_sec_per_task должен применяться реально per-task, иначе
            # один зависший task "убивает" весь reader и мы теряем уже найденные evidence.
            new_evidence = await self._reader(state)
            state.timings_ms["reader_ms"] = int((time.monotonic() - stage_started) * 1000)
            if self._audit_cfg is not None and self._run_id is not None:
                audit_write_event(
                    cfg=self._audit_cfg,
                    run_id=self._run_id,
                    event="stage_end",
                    payload={
                        "iteration": iteration,
                        "stage": "reader",
                        "elapsed_ms": int((time.monotonic() - stage_started) * 1000),
                        "new_evidence_items": len(new_evidence),
                    },
                )
        except (TimeoutError, asyncio.TimeoutError):
            state.status = "partial"
            state.errors.append(
                {
                    "kind": "stage_timeout",
                    "iteration": iteration,
                    "stage": "reader",
                    "timeout_sec": self._options.reader_timeout_sec_per_task,
                },
            )
            state.verification = VerificationReport(
                iteration=iteration,
                evidence_sufficiency=False,
                retrieval_grade="ambiguous",
                next_action="stop_partial",
            )
            return True
        state.scratchpad.extend(new_evidence)
        produced_by_task = {ev.task_id for ev in new_evidence}
        for item in state.search_trajectory:
            if item.iteration == iteration and item.task_id in produced_by_task:
                item.produced_new_evidence = True
            elif item.iteration == iteration and item.produced_new_evidence is None:
                item.produced_new_evidence = False

        try:
            stage_started = time.monotonic()
            if self._options.verifier_timeout_sec is None:
                state.verification = await self._verifier(state, start)
            else:
                state.verification = await asyncio.wait_for(
                    self._verifier(state, start),
                    timeout=float(self._options.verifier_timeout_sec),
                )
            state.timings_ms["verifier_ms"] = int((time.monotonic() - stage_started) * 1000)
            if self._audit_cfg is not None and self._run_id is not None:
                audit_write_event(
                    cfg=self._audit_cfg,
                    run_id=self._run_id,
                    event="stage_end",
                    payload={
                        "iteration": iteration,
                        "stage": "verifier",
                        "elapsed_ms": int((time.monotonic() - stage_started) * 1000),
                        "next_action": state.verification.next_action if state.verification else None,
                    },
                )
        except (TimeoutError, asyncio.TimeoutError):
            state.status = "partial"
            state.errors.append(
                {
                    "kind": "stage_timeout",
                    "iteration": iteration,
                    "stage": "verifier",
                    "timeout_sec": self._options.verifier_timeout_sec,
                },
            )
            state.verification = VerificationReport(
                iteration=iteration,
                evidence_sufficiency=False,
                retrieval_grade="ambiguous",
                next_action="stop_partial",
            )
            return True
        _apply_covered_task_statuses(state)
        _ensure_aspect_plan_from_tasks(state)

        if state.verification.final_context_chunk_ids:
            state.final_context_chunk_ids = list(state.verification.final_context_chunk_ids)

        if state.verification.next_action == "replan":
            state.pending_replan_suggestions = list(state.verification.replan_suggestions)

        if debug:
            _append_iteration_trace(state, iteration=iteration, skip_planner=skip_planner)

        return state.verification.next_action in {"synthesize", "stop_partial"}

    async def run(  # noqa: PLR0912
        self,
        *,
        user_query: str,
        filter_metadata: dict[str, Any] | None,
        top_k: int,
        debug: bool = False,
        include_full_trace: bool = True,
        cleaned_query: str | None = None,
    ) -> dict[str, Any]:
        run_id = str(uuid4())
        audit_cfg = DeepResearchAuditConfig(
            enabled=bool(getattr(settings, "deep_research_audit_enabled", False)),
            directory=str(getattr(settings, "deep_research_audit_dir", "")),
        )
        self._audit_cfg = audit_cfg
        self._run_id = run_id
        state = ResearchState(user_query=user_query, options=self._options)
        cq = (cleaned_query or "").strip()
        if cq:
            state.cleaned_query = cq
        state.retrieval_filter_hint = _retrieval_filter_hint_from_metadata(filter_metadata)
        start = time.monotonic()
        deadline_at: float | None = (
            start + float(self._options.deadline_sec) if self._options.deadline_sec is not None else None
        )
        audit_write_event(
            cfg=audit_cfg,
            run_id=run_id,
            event="started",
            payload={
                "user_query": user_query,
                "cleaned_query": state.cleaned_query,
                "filter_metadata": filter_metadata,
                "options": state.options.model_dump(mode="json"),
            },
        )
        state.baseline_digest = await _collect_baseline_digest(
            state=state,
            rag_chain=self._rag_chain,
            filter_metadata=filter_metadata,
            top_k=top_k,
            expander_deps=self._expander_deps,
            hierarchical_context_deps=self._hierarchical_context_deps,
        )
        state.timings_ms["baseline_retrieval_ms"] = state.baseline_digest.latency_ms or 0
        audit_write_event(
            cfg=audit_cfg,
            run_id=run_id,
            event="baseline_retrieval_end",
            payload=state.baseline_digest.model_dump(mode="json"),
        )
        await _run_pattern_first_phase(
            state=state,
            es_client=self._es_client,
            chunk_repo=(self._expander_deps or {}).get("chunk_repo"),
            llm=self._planner_llm,
            filter_metadata=filter_metadata,
            audit_cfg=audit_cfg,
            run_id=run_id,
        )
        skip_semantic_loop = _pattern_first_is_sufficient(state)
        if skip_semantic_loop:
            state.status = "completed"
            state.final_context_chunk_ids = [
                cid
                for entry in state.research_notebook
                for cid in entry.chunk_ids[:3]
                if cid not in state.final_context_chunk_ids
            ]
            audit_write_event(
                cfg=audit_cfg,
                run_id=run_id,
                event="pattern_first_sufficient",
                payload={
                    "hits": len(state.pattern_hits),
                    "clusters": len(state.corpus_clusters),
                    "notebook_entries": len(state.research_notebook),
                    "final_context_chunk_ids": [str(cid) for cid in state.final_context_chunk_ids],
                },
            )
            if debug:
                state.trace.append(
                    {
                        "iteration": None,
                        "summary": (
                            "pattern_first_sufficient "
                            f"hits={len(state.pattern_hits)} clusters={len(state.corpus_clusters)} "
                            f"notebook={len(state.research_notebook)}"
                        ),
                        "summary_dict": {
                            "stage": "pattern_first",
                            "pattern_first_sufficient": True,
                            "pattern_hits": len(state.pattern_hits),
                            "corpus_clusters": len(state.corpus_clusters),
                            "notebook_entries": len(state.research_notebook),
                            "research_decisions": len(state.research_decisions),
                            "understanding": (
                                state.research_decisions[-1].understanding
                                if state.research_decisions
                                else None
                            ),
                        },
                    },
                )

        plan_history: list[tuple[str, int, Plan]] = []
        try:
            try:
                for iteration in range(0 if skip_semantic_loop else self._options.max_iterations):
                    state.iteration = iteration
                    audit_write_event(
                        cfg=audit_cfg,
                        run_id=run_id,
                        event="iteration_begin",
                        payload={"iteration": iteration},
                    )
                    if deadline_at is not None:
                        remaining = deadline_at - time.monotonic()
                        if remaining <= 0:
                            state.status = "partial"
                            break
                    else:
                        remaining = None

                    try:
                        if remaining is None:
                            finished = await self._run_single_iteration(
                                state=state,
                                start=start,
                                iteration=iteration,
                                filter_metadata=filter_metadata,
                                top_k=top_k,
                                debug=debug,
                            )
                        else:
                            finished = await asyncio.wait_for(
                                self._run_single_iteration(
                                    state=state,
                                    start=start,
                                    iteration=iteration,
                                    filter_metadata=filter_metadata,
                                    top_k=top_k,
                                    debug=debug,
                                ),
                                timeout=remaining,
                            )
                    except (TimeoutError, asyncio.TimeoutError):
                        state.status = "partial"
                        state.errors.append(
                            {
                                "kind": "deadline_timeout",
                                "iteration": iteration,
                                "stage": "iteration",
                                "deadline_sec": self._options.deadline_sec,
                            },
                        )
                        if debug:
                            # Снимаем trace даже при таймауте: это главный инструмент понять,
                            # что было eligible/blocked и на чём "зависло".
                            _append_iteration_trace(state, iteration=iteration, skip_planner=False)
                        audit_write_event(
                            cfg=audit_cfg,
                            run_id=run_id,
                            event="timeout",
                            payload={
                                "iteration": iteration,
                                "stage": "iteration",
                                "deadline_sec": self._options.deadline_sec,
                            },
                        )
                        break
                    audit_write_snapshot(
                        cfg=audit_cfg,
                        run_id=run_id,
                        snapshot=state.model_dump(mode="json"),
                        suffix="latest",
                    )
                    _audit_export_plan_dag_artifacts(
                        audit_cfg=audit_cfg,
                        run_id=run_id,
                        plan=state.plan,
                        tag=f"iter{iteration:02d}",
                        iteration=iteration,
                    )
                    if state.plan is not None:
                        plan_history.append((f"iter{iteration:02d}", iteration, state.plan.model_copy(deep=True)))
                    audit_write_event(
                        cfg=audit_cfg,
                        run_id=run_id,
                        event="iteration_end",
                        payload={
                            "iteration": iteration,
                            "status": state.status,
                            "scratchpad_size": len(state.scratchpad),
                            "final_context_chunk_ids": [str(x) for x in state.final_context_chunk_ids],
                            "next_action": state.verification.next_action if state.verification else None,
                        },
                    )
                    if finished and state.verification:
                        state.status = "completed" if state.verification.next_action == "synthesize" else "partial"
                        break
            except (TimeoutError, asyncio.CancelledError):
                # Логика: deep research должен возвращать partial state (trace/audit), а не падать наружу.
                state.status = "partial"
                state.errors.append(
                    {
                        "kind": "deadline_timeout",
                        "iteration": state.iteration,
                        "stage": "run",
                        "deadline_sec": self._options.deadline_sec,
                    },
                )
                audit_write_event(cfg=audit_cfg, run_id=run_id, event="timeout", payload={"stage": "run"})
        finally:
            audit_write_snapshot(cfg=audit_cfg, run_id=run_id, snapshot=state.model_dump(mode="json"), suffix="final")
            _audit_export_plan_dag_artifacts(
                audit_cfg=audit_cfg,
                run_id=run_id,
                plan=state.plan,
                tag="final",
                iteration=None,
            )
            snapshots_for_merge: list[tuple[str, int | None, Plan | None]] = list(plan_history)
            if state.plan is not None:
                fp = state.plan.model_copy(deep=True)
                if not snapshots_for_merge or not _plan_json_equal(snapshots_for_merge[-1][2], fp):
                    snapshots_for_merge.append(("final", None, fp))
            _audit_export_merged_plan_dag_artifacts(
                audit_cfg=audit_cfg,
                run_id=run_id,
                snapshots=snapshots_for_merge,
            )

        state.value_report = _build_value_report(state)
        _apply_baseline_context_safety(state)
        _apply_notebook_context_safety(state)
        state.value_report = _build_value_report(state)
        # Synthesizer: build context from final chunk ids
        synthesis_query = (state.cleaned_query or state.user_query).strip()
        if deadline_at is not None:
            remaining = deadline_at - time.monotonic()
            if remaining <= 0:
                remaining = 0.001
        else:
            remaining = None

        try:
            synth_started = time.monotonic()
            if self._options.synthesis == "mechanics_fundamentals":
                synth_coro = _run_synthesizer_mechanics(
                    rag_chain=self._rag_chain,
                    es_client=self._es_client,
                    user_query=synthesis_query or state.user_query,
                    chunk_ids=state.final_context_chunk_ids,
                    audit_cfg=audit_cfg,
                    run_id=run_id,
                )
            elif self._options.synthesis == "geography_fundamentals":
                synth_coro = _run_synthesizer_geography(
                    rag_chain=self._rag_chain,
                    es_client=self._es_client,
                    user_query=synthesis_query or state.user_query,
                    chunk_ids=state.final_context_chunk_ids,
                    audit_cfg=audit_cfg,
                    run_id=run_id,
                )
            else:
                synth_coro = _run_synthesizer(
                    rag_chain=self._rag_chain,
                    es_client=self._es_client,
                    llm=self._synthesis_llm,
                    user_query=synthesis_query or state.user_query,
                    chunk_ids=state.final_context_chunk_ids,
                    state=state,
                    audit_cfg=audit_cfg,
                    run_id=run_id,
                )

            if remaining is None:
                result = await synth_coro
            else:
                result = await asyncio.wait_for(synth_coro, timeout=remaining)
            state.timings_ms["synthesis_ms"] = int((time.monotonic() - synth_started) * 1000)
            audit_write_event(
                cfg=audit_cfg,
                run_id=run_id,
                event="stage_end",
                payload={
                    "stage": "synthesis",
                    "elapsed_ms": int((time.monotonic() - synth_started) * 1000),
                    "status": result.get("status"),
                    "synthesis_kind": result.get("synthesis_kind") or "rag",
                },
            )
        except (TimeoutError, asyncio.TimeoutError):
            state.status = "partial"
            result = {
                "answer": "Превышен deadline deep research — не успели завершить синтез.",
                "sources": [],
                "status": "context_insufficient",
            }
            state.timings_ms["synthesis_ms"] = int((time.monotonic() - synth_started) * 1000)
            state.errors.append(
                {
                    "kind": "deadline_timeout",
                    "iteration": state.iteration,
                    "stage": "synthesis",
                    "deadline_sec": self._options.deadline_sec,
                },
            )
            audit_write_event(cfg=audit_cfg, run_id=run_id, event="timeout", payload={"stage": "synthesis"})
        if debug:
            result["deep_research_baseline_digest"] = (
                state.baseline_digest.model_dump(mode="json") if state.baseline_digest else None
            )
            result["deep_research_aspect_plan"] = state.aspect_plan.model_dump(mode="json") if state.aspect_plan else None
            result["deep_research_value_report"] = (
                state.value_report.model_dump(mode="json") if state.value_report else None
            )
            result["deep_research_pattern_hits"] = [hit.model_dump(mode="json") for hit in state.pattern_hits]
            result["deep_research_corpus_clusters"] = [
                cluster.model_dump(mode="json") for cluster in state.corpus_clusters
            ]
            result["deep_research_notebook"] = [entry.model_dump(mode="json") for entry in state.research_notebook]
            result["deep_research_decisions"] = [
                decision.model_dump(mode="json") for decision in state.research_decisions
            ]
            result["deep_research_trace_light"] = [
                {"iteration": t.get("iteration"), "summary": t.get("summary"), "summary_dict": t.get("summary_dict")}
                for t in state.trace
            ]
            if include_full_trace:
                result["deep_research_trace"] = state.model_dump(mode="json")
        return result


async def _run_executor(  # noqa: PLR0913
    *,
    state: ResearchState,
    retriever: Any,
    llm: Any,
    postprocess_config: Any | None,
    expander_deps: dict[str, Any] | None,
    hierarchical_context_deps: dict[str, Any] | None,
    filter_metadata: dict[str, Any] | None,
    top_k: int,
    max_total_candidates: int,
    max_parallel: int,
    started_at_monotonic: float,
    audit_cfg: DeepResearchAuditConfig | None = None,
    run_id: str | None = None,
) -> None:
    plan = state.plan
    eligible, _blocked = partition_pending(plan)
    eligible_ordered = topological_sort_tasks(eligible)

    semaphore = asyncio.Semaphore(max_parallel)
    collected: list[tuple[str, str, list[Any]]] = []

    async def _run_query(task: Task, q: str) -> None:
        task_id = task.task_id
        async with semaphore:
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="retrieval_query_begin",
                    payload={
                        "iteration": state.iteration,
                        "task_id": task_id,
                        "query": q,
                    },
                )
            started = time.monotonic()
            try:
                # Логика: одна зависшая retrieval-query не должна стопорить весь executor.
                # Ограничиваем временем до общего deadline (если он задан).
                timeout_s: float | None = None
                if state.options.deadline_sec is not None:
                    remaining = float(state.options.deadline_sec) - (time.monotonic() - started_at_monotonic)
                    timeout_s = max(0.001, remaining)
                docs, _dbg = await asyncio.wait_for(
                    retrieve_enriched_documents(
                        base_query=q,
                        retriever=retriever,
                        llm=llm,
                        postprocess_config=postprocess_config,
                        filter_metadata=filter_metadata,
                        top_k=top_k,
                        expander_deps=expander_deps,
                        hierarchical_context_deps=hierarchical_context_deps,
                        use_hierarchical=False,
                        max_query_variants=state.options.max_query_variants_per_task,
                    ),
                    timeout=timeout_s,
                )
            except (TimeoutError, asyncio.CancelledError):
                docs, _dbg = [], {}
                if audit_cfg is not None and run_id is not None:
                    audit_write_event(
                        cfg=audit_cfg,
                        run_id=run_id,
                        event="retrieval_query_timeout",
                        payload={
                            "iteration": state.iteration,
                            "task_id": task_id,
                            "query": q,
                            "elapsed_ms": int((time.monotonic() - started) * 1000),
                        },
                    )
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="retrieval_query_end",
                    payload={
                        "iteration": state.iteration,
                        "task_id": task_id,
                        "query": q,
                        "docs": len(docs),
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                    },
                )
            collected.append((task_id, q, docs))
            trajectory = SearchTrajectoryItem(
                iteration=state.iteration,
                task_id=task_id,
                aspect_ids=list(task.aspect_ids),
                query=q,
                candidates_count=len(docs),
                elapsed_ms=int((time.monotonic() - started) * 1000),
            )
            state.search_trajectory.append(trajectory)
            state.retrieval_query_timings.append(
                {
                    "iteration": state.iteration,
                    "task_id": task_id,
                    "aspect_ids": list(task.aspect_ids),
                    "query": q,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                    "docs": len(docs),
                },
            )

    await asyncio.gather(
        *[_run_query(t, q) for t in eligible_ordered for q in t.search_queries],
        return_exceptions=True,
    )

    # Merge per-task docs, cap globally, store as RetrievalResult with chunk ids.
    seen: set[str] = set()
    global_left = max_total_candidates
    by_task: dict[str, list[Any]] = {}
    for task_id, _q, docs in collected:
        if task_id not in by_task:
            by_task[task_id] = []
        for d in docs:
            meta = getattr(d, "metadata", {}) or {}
            cid = str(meta.get("chunk_id") or (meta.get("chunk_ids") or [None])[0] or "")
            if not cid or cid in seen:
                continue
            if global_left <= 0:
                break
            seen.add(cid)
            by_task[task_id].append(d)
            global_left -= 1

    for task_id, docs in by_task.items():
        candidates: list[RetrievedChunk] = []
        for d in docs:
            meta = getattr(d, "metadata", {}) or {}
            cid_raw = meta.get("chunk_id") or (meta.get("chunk_ids") or [None])[0]
            try:
                cid = UUID(str(cid_raw))
            except (TypeError, ValueError):
                continue
            candidates.append(
                RetrievedChunk(
                    chunk_id=cid,
                    score=meta.get("score"),
                    metadata=dict(meta),
                    rank_features={},
                ),
            )
        state.retrieval_cache[task_id] = RetrievalResult(
            task_id=task_id,
            query="",
            candidates=candidates,
        )


async def _run_synthesizer(
    *,
    rag_chain: Any,
    es_client: Any,
    llm: Any,
    user_query: str,
    chunk_ids: list[UUID],
    state: ResearchState | None = None,
    audit_cfg: DeepResearchAuditConfig | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    if not chunk_ids:
        # behave like empty context in RAG
        return {
            "result": "В контексте документов нет ответа.",
            "source_documents": [],
            "status": "context_insufficient",
            "chunks_used": [],
        }

    texts = await es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids)
    docs: list[Document] = []
    for cid in chunk_ids:
        text = texts.get(cid)
        if not isinstance(text, str) or not text:
            continue
        docs.append(Document(page_content=text, metadata={"chunk_id": str(cid), "score": 0.0}))

    if not docs:
        return {
            "result": "В контексте документов нет ответа.",
            "source_documents": [],
            "status": "context_insufficient",
            "chunks_used": [],
        }

    context = build_numbered_context(docs)
    synthesis_system = RAG_SYSTEM_PROMPT + RAG_DEEP_RESEARCH_SYNTHESIS_APPEND
    synthesis_query = _build_synthesis_query(user_query, state) if state is not None else user_query
    llm_messages = _build_llm_messages(
        context,
        synthesis_query,
        None,
        use_hierarchical=False,
        system_prompt_base=synthesis_system,
    )
    if audit_cfg is not None and run_id is not None:
        msg_dicts: list[dict[str, Any]] = [
            {
                "type": type(m).__name__,
                "content": getattr(m, "content", None),
                "additional_kwargs": getattr(m, "additional_kwargs", None),
            }
            for m in llm_messages
        ]
        audit_write_event(
            cfg=audit_cfg,
            run_id=run_id,
            event="synthesis_llm_begin",
            payload={
                "n_messages": len(llm_messages),
                "context_chars": len(context),
                "user_query_len": len(synthesis_query),
                "messages_artifact": audit_write_json_artifact(
                    cfg=audit_cfg,
                    run_id=run_id,
                    name="synthesis.llm_messages",
                    obj=msg_dicts,
                ),
            },
        )
    started = time.monotonic()
    try:
        enable_thinking = getattr(settings, "deep_research_synthesis_enable_thinking", None)
        if enable_thinking is None:
            enable_thinking = bool(getattr(settings, "llm_enable_thinking", False))
        extra_body = (
            {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": True}}
            if bool(enable_thinking)
            else None
        )
        # Convert LangChain messages to OpenAI dicts.
        msg_dicts: list[dict[str, str]] = []
        for m in llm_messages:
            role = "user"
            if type(m).__name__.lower().startswith("system"):
                role = "system"
            elif type(m).__name__.lower().startswith("ai"):
                role = "assistant"
            msg_dicts.append({"role": role, "content": getattr(m, "content", "")})
        r = await chat_completions_with_reasoning(
            messages=msg_dicts,
            model=getattr(llm, "model_name", None) or getattr(llm, "model", None) or None,
            temperature=0,
            timeout_s=120,
            extra_body=extra_body,
        )
        raw_text = r.content or ""
        reasoning_payload = {"reasoning": r.reasoning, "usage": r.usage, "message_keys": sorted(r.message_dict.keys())}
    except Exception:
        out = await llm.ainvoke(llm_messages)
        raw_text = getattr(out, "content", None) or str(out)
        reasoning_payload = extract_reasoning_payload(out)
    if audit_cfg is not None and run_id is not None:
        reasoning_text = (
            reasoning_payload.get("reasoning")
            or reasoning_payload.get("reasoning_content")
            or reasoning_payload.get("thinking")
            or reasoning_payload.get("thinking_content")
        )
        audit_write_event(
            cfg=audit_cfg,
            run_id=run_id,
            event="synthesis_llm_end",
            payload={
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "text_len": len(raw_text),
                "text_preview": raw_text[:4000],
                "reasoning_artifact": (
                    audit_write_json_artifact(
                        cfg=audit_cfg,
                        run_id=run_id,
                        name="synthesis.reasoning",
                        obj=reasoning_payload,
                    )
                    if reasoning_payload
                    else None
                ),
                "reasoning_text_artifact": (
                    audit_write_text_artifact(
                        cfg=audit_cfg,
                        run_id=run_id,
                        name="synthesis.reasoning_text",
                        text=str(reasoning_text),
                    )
                    if isinstance(reasoning_text, str) and reasoning_text.strip()
                    else None
                ),
                "raw_text_artifact": audit_write_text_artifact(
                    cfg=audit_cfg,
                    run_id=run_id,
                    name="synthesis.raw_text",
                    text=raw_text,
                ),
            },
        )
    # Reuse same validation/refine machinery as RAGChain (включаем refine для DR-синтеза при необходимости)
    post_cfg = getattr(rag_chain, "_postprocess_config", None)
    if post_cfg is not None:
        post_cfg = _DrSynthesisPostprocessConfig(post_cfg)
    final_text, refine_used, validation_report, validation_warning, status, refine_attempts, quality_gate_status = (
        await _validate_and_refine(
            raw_answer=raw_text,
            source_docs=docs,
            postprocess_config=post_cfg,
            llm=llm,
            context=context,
            question_for_refine=synthesis_query,
        )
    )

    result: dict[str, Any] = {
        "result": final_text,
        "source_documents": docs,
        "status": status,
        "refine_attempts": refine_attempts,
        "quality_gate_status": quality_gate_status,
    }
    result["chunks_used"] = build_chunks_used(docs)
    if refine_used:
        result["refine_used"] = True
    if validation_report is not None:
        result["validation_report"] = validation_report
    if validation_warning is not None:
        result["validation_warning"] = validation_warning
    return result


async def _run_synthesizer_mechanics(
    *,
    rag_chain: Any,
    es_client: Any,
    user_query: str,
    chunk_ids: list[UUID],
    audit_cfg: DeepResearchAuditConfig | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Финальный синтез: MechanicsFundamentalsV0 по чанкам из final_context_chunk_ids."""
    _ = user_query  # зарезервировано для будущего уточнения промпта
    if not chunk_ids:
        return {
            "result": "",
            "mechanics_fundamentals": None,
            "source_documents": [],
            "status": "context_insufficient",
            "synthesis_kind": "mechanics_fundamentals",
        }

    texts = await es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids)
    docs: list[Document] = []
    pile_entries: list[PileEntry] = []
    for cid in chunk_ids:
        text = texts.get(cid)
        if not text:
            continue
        docs.append(Document(page_content=text, metadata={"chunk_id": str(cid), "score": 0.0}))
        pile_entries.append(
            PileEntry(
                chunk_id=str(cid),
                chunk_excerpt=text,
                routing_hint="deep_research: final_context_chunk",
                evidence_quote=None,
            ),
        )

    if not pile_entries:
        return {
            "result": "",
            "mechanics_fundamentals": None,
            "source_documents": [],
            "status": "context_insufficient",
            "synthesis_kind": "mechanics_fundamentals",
        }

    mf = await synthesize_mechanics_fundamentals(pile_entries, llm=rag_chain.llm)
    if audit_cfg is not None and run_id is not None:
        audit_write_event(
            cfg=audit_cfg,
            run_id=run_id,
            event="synthesis_mechanics_end",
            payload={
                "chunks": len(chunk_ids),
                "pile_entries": len(pile_entries),
                "summary_len": len(getattr(mf, "summary", "") or ""),
            },
        )

    result: dict[str, Any] = {
        "result": mf.summary,
        "mechanics_fundamentals": mf.model_dump(mode="json"),
        "source_documents": docs,
        "status": "ok",
        "synthesis_kind": "mechanics_fundamentals",
        "chunks_used": build_chunks_used(docs),
        "quality_gate_status": None,
        "refine_attempts": 0,
        "refine_used": False,
    }
    return result


async def _run_synthesizer_geography(
    *,
    rag_chain: Any,
    es_client: Any,
    user_query: str,
    chunk_ids: list[UUID],
    audit_cfg: DeepResearchAuditConfig | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Финальный синтез: GeographyFundamentalsV0 по чанкам из final_context_chunk_ids."""
    _ = user_query
    if not chunk_ids:
        return {
            "result": "",
            "geography_fundamentals": None,
            "source_documents": [],
            "status": "context_insufficient",
            "synthesis_kind": "geography_fundamentals",
        }

    texts = await es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids)
    docs: list[Document] = []
    pile_entries: list[PileEntry] = []
    for cid in chunk_ids:
        text = texts.get(cid)
        if not text:
            continue
        docs.append(Document(page_content=text, metadata={"chunk_id": str(cid), "score": 0.0}))
        pile_entries.append(
            PileEntry(
                chunk_id=str(cid),
                chunk_excerpt=text,
                routing_hint="deep_research: final_context_chunk",
                evidence_quote=None,
            ),
        )

    if not pile_entries:
        return {
            "result": "",
            "geography_fundamentals": None,
            "source_documents": [],
            "status": "context_insufficient",
            "synthesis_kind": "geography_fundamentals",
        }

    gf = await synthesize_geography_fundamentals(pile_entries, llm=rag_chain.llm)
    if audit_cfg is not None and run_id is not None:
        audit_write_event(
            cfg=audit_cfg,
            run_id=run_id,
            event="synthesis_geography_end",
            payload={
                "chunks": len(chunk_ids),
                "pile_entries": len(pile_entries),
                "summary_len": len(getattr(gf, "summary", "") or ""),
            },
        )

    result: dict[str, Any] = {
        "result": gf.summary,
        "geography_fundamentals": gf.model_dump(mode="json"),
        "source_documents": docs,
        "status": "ok",
        "synthesis_kind": "geography_fundamentals",
        "chunks_used": build_chunks_used(docs),
        "quality_gate_status": None,
        "refine_attempts": 0,
        "refine_used": False,
    }
    return result


async def _mock_planner(state: ResearchState) -> Plan:
    # A minimal plan: one fact search with the original query.
    task = Task(
        task_id="task_1",
        kind="fact_search",
        goal="Найти релевантные фрагменты для ответа",
        search_queries=[state.user_query],
        depends_on=[],
        aspect_ids=["answer"],
        priority=0,
        expected_evidence_type="summary_ok",
        done_when="Есть 1+ релевантных фрагмента",
        status="pending",
    )
    return Plan(schema_version="v1", tasks=[task], plan_notes="mock")


async def _mock_reader(state: ResearchState) -> list[EvidenceItem]:
    # Use top chunk ids as weak evidence; no quotes in v1 mock.
    chunk_ids: list[UUID] = [c.chunk_id for rr in state.retrieval_cache.values() for c in rr.candidates[:2]]
    if not chunk_ids:
        return []
    support = [SupportItem(chunk_id=cid, exact_quote=None, relevance_note="Релевантный фрагмент") for cid in chunk_ids]
    return [
        EvidenceItem(
            task_id="task_1",
            claim_id=str(uuid4()),
            claim="Найдены релевантные фрагменты для ответа.",
            confidence=0.4,
            supports=support,
            aspect_ids=["answer"],
        ),
    ]


async def _real_reader(
    *,
    state: ResearchState,
    llm: Any,
    es_client: Any,
    postprocess_config: Any | None,
    audit_cfg: DeepResearchAuditConfig | None = None,
    run_id: str | None = None,
) -> list[EvidenceItem]:
    if not state.plan:
        return []
    quote_threshold = float(
        getattr(postprocess_config, "rag_quote_similarity_threshold", 0.95)
        if postprocess_config is not None
        else 0.95,
    )
    task_by_id = build_task_index(state.plan)
    eligible, _blocked = partition_pending(state.plan)
    eligible_ids = {t.task_id for t in eligible}

    chunk_texts: dict[UUID, str] = {}
    evidence: list[EvidenceItem] = []
    for task in state.plan.tasks:
        if task.status != "pending":
            continue
        if task.task_id not in eligible_ids:
            continue
        rr = state.retrieval_cache.get(task.task_id)
        if rr is None or not rr.candidates:
            continue
        top_n = int(getattr(state.options, "reader_top_chunks_per_task", 8))
        top_candidates = rr.candidates[: max(1, top_n)]
        chunk_ids = [c.chunk_id for c in top_candidates]
        texts = await es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids)
        for cid, text in texts.items():
            if text:
                chunk_texts[cid] = text
        docs = [
            Document(page_content=text, metadata={"chunk_id": str(cid)})
            for cid in chunk_ids
            if (text := chunk_texts.get(cid))
        ]
        if not docs:
            continue
        if audit_cfg is not None and run_id is not None:
            audit_write_event(
                cfg=audit_cfg,
                run_id=run_id,
                event="reader_task_begin",
                payload={
                    "iteration": state.iteration,
                    "task_id": task.task_id,
                    "goal": task.goal,
                    "n_chunks": len(docs),
                    "chunk_ids": [str(d.metadata.get("chunk_id", "")) for d in docs],
                },
            )
        started = time.monotonic()
        try:
            # Важно: timeout — на одну задачу, а не на весь reader.
            if state.options.reader_timeout_sec_per_task is None:
                items = await read_evidence_for_task(
                    state=state,
                    task=task,
                    chunks=docs,
                    llm=llm,
                    audit_cfg=audit_cfg,
                    run_id=run_id,
                )
            else:
                items = await asyncio.wait_for(
                    read_evidence_for_task(
                        state=state,
                        task=task,
                        chunks=docs,
                        llm=llm,
                        audit_cfg=audit_cfg,
                        run_id=run_id,
                    ),
                    timeout=float(state.options.reader_timeout_sec_per_task),
                )
        except asyncio.CancelledError:
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="reader_task_cancelled",
                    payload={
                        "iteration": state.iteration,
                        "task_id": task.task_id,
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                    },
                )
            raise
        except Exception as e:  # pylint: disable=broad-exception-caught
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="reader_task_error",
                    payload={
                        "iteration": state.iteration,
                        "task_id": task.task_id,
                        "error": str(e),
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                    },
                )
            # Логика: один провал reader-task не должен ронять весь DR; продолжаем.
            continue
        finally:
            state.reader_task_timings.append(
                {
                    "iteration": state.iteration,
                    "task_id": task.task_id,
                    "goal": task.goal,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                },
            )
        if audit_cfg is not None and run_id is not None:
            audit_write_event(
                cfg=audit_cfg,
                run_id=run_id,
                event="reader_task_end",
                payload={
                    "iteration": state.iteration,
                    "task_id": task.task_id,
                    "evidence_items": len(items),
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                },
            )
        evidence.extend(
            apply_quote_gate(
                evidence_items=items,
                task_by_id=task_by_id,
                chunk_texts=chunk_texts,
                similarity_threshold=quote_threshold,
            ),
        )
    return evidence


async def _mock_verifier(state: ResearchState, _started_at_monotonic: float) -> VerificationReport:
    chunk_ids: list[UUID] = [s.chunk_id for ev in state.scratchpad for s in ev.supports]
    # For v1 mock: if we have any evidence, synthesize.
    next_action: NextAction = "synthesize" if chunk_ids else "stop_partial"
    return VerificationReport(
        iteration=state.iteration,
        coverage={
            "aspects_expected": ["answer"],
            "aspects_covered": ["answer"] if chunk_ids else [],
            "aspects_missing": [],
        },
        evidence_sufficiency=bool(chunk_ids),
        retrieval_grade="ambiguous",
        contradictions=[],
        next_action=next_action,
        replan_suggestions=[],
        final_context_chunk_ids=chunk_ids,
        covered_task_ids=[],
    )


async def _real_verifier(state: ResearchState, started_at_monotonic: float) -> VerificationReport:
    return await verify_state(state=state, started_at_monotonic=started_at_monotonic)
