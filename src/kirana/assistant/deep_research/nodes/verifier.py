from __future__ import annotations

import time
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from uuid import UUID

from kirana.assistant.deep_research.dag import partition_pending
from kirana.assistant.deep_research.schemas import (
    EvidenceItem,
    NextAction,
    Plan,
    ReplanSuggestion,
    ResearchState,
    RetrievalGrade,
    Task,
    VerificationReport,
)


def _evidence_by_task(scratchpad: list[EvidenceItem]) -> dict[str, list[EvidenceItem]]:
    by_task: dict[str, list[EvidenceItem]] = defaultdict(list)
    for ev in scratchpad:
        by_task[ev.task_id].append(ev)
    return dict(by_task)


def _task_is_covered(task: Task, evidence_items: list[EvidenceItem]) -> bool:
    if not evidence_items:
        return False
    if task.expected_evidence_type == "quote_required":
        for ev in evidence_items:
            for s in ev.supports:
                if (s.exact_quote or "").strip():
                    return True
        return False
    return any(ev.supports for ev in evidence_items)


def infer_retrieval_grade(state: ResearchState) -> RetrievalGrade:  # noqa: PLR0911
    """Эвристика по retrieval_cache только для eligible pending (depends_on выполнены).

    Заблокированные pending задачи не считаем «пустым retrieval». ``incorrect`` — когда
    по всем eligible нет кандидатов; ``ambiguous`` — смешанный исход или только blocked.
    """
    plan = state.plan
    if not plan:
        return "ambiguous"

    pending = [t for t in plan.tasks if t.status == "pending"]
    if not pending:
        return "correct"

    eligible, blocked = partition_pending(plan)
    if not eligible and blocked:
        return "ambiguous"

    if not eligible:
        return "correct"

    empty = sum(
        1
        for t in eligible
        if not (rr := state.retrieval_cache.get(t.task_id)) or not rr.candidates
    )
    n_eligible = len(eligible)
    if empty == n_eligible:
        return "incorrect"
    if empty > 0:
        return "ambiguous"
    return "correct"


async def verify_state(  # noqa: C901, PLR0912, PLR0915
    *,
    state: ResearchState,
    started_at_monotonic: float,
) -> VerificationReport:
    plan: Plan | None = state.plan
    tasks: list[Task] = list(plan.tasks) if plan else []
    _, blocked_pending = partition_pending(plan)
    blocked_ids = {t.task_id for t in blocked_pending}

    evidence_by_task = _evidence_by_task(state.scratchpad)
    grade = infer_retrieval_grade(state)

    deadline = state.options.deadline_sec
    is_deadline = deadline is not None and (time.monotonic() - started_at_monotonic) > deadline
    is_last_iter = state.iteration + 1 >= state.options.max_iterations

    if state.aspect_plan is not None and state.aspect_plan.aspects:
        task_by_id = {t.task_id: t for t in tasks}
        aspect_to_evidence: dict[str, list[EvidenceItem]] = defaultdict(list)
        for ev in state.scratchpad:
            aspect_ids = list(ev.aspect_ids)
            if not aspect_ids and (task := task_by_id.get(ev.task_id)) is not None:
                aspect_ids = list(task.aspect_ids)
            for aspect_id in aspect_ids:
                if ev.supports:
                    aspect_to_evidence[aspect_id].append(ev)

        aspect_to_tasks: dict[str, list[Task]] = defaultdict(list)
        for task in tasks:
            for aspect_id in task.aspect_ids:
                aspect_to_tasks[aspect_id].append(task)

        aspects_expected: list[str] = []
        aspects_covered: list[str] = []
        aspects_partial: list[str] = []
        aspects_missing: list[str] = []
        high_missing: list[str] = []

        for aspect in state.aspect_plan.aspects:
            aspects_expected.append(aspect.question)
            evs = aspect_to_evidence.get(aspect.aspect_id, [])
            related_tasks = aspect_to_tasks.get(aspect.aspect_id, [])
            has_candidates = any(
                (rr := state.retrieval_cache.get(t.task_id)) is not None and bool(rr.candidates)
                for t in related_tasks
            )
            if evs:
                aspect.status = "covered"
                aspects_covered.append(aspect.question)
            elif has_candidates:
                aspect.status = "partial"
                aspects_partial.append(aspect.question)
                if aspect.importance == "high":
                    high_missing.append(aspect.aspect_id)
            else:
                aspect.status = "missing"
                aspects_missing.append(aspect.question)
                if aspect.importance == "high":
                    high_missing.append(aspect.aspect_id)

        covered_task_ids: list[str] = []
        covered_set: set[str] = set()
        for task in tasks:
            if task.status != "pending":
                continue
            if task.status == "pending" and task.task_id in blocked_ids:
                continue
            items = evidence_by_task.get(task.task_id, [])
            if _task_is_covered(task, items):
                covered_task_ids.append(task.task_id)
                covered_set.add(task.task_id)

        chunk_ids: list[UUID] = []
        seen: set[UUID] = set()
        covered_aspect_ids = {a.aspect_id for a in state.aspect_plan.aspects if a.status == "covered"}
        for ev in state.scratchpad:
            fallback_task = task_by_id.get(ev.task_id)
            ev_aspects = set(ev.aspect_ids) or set(fallback_task.aspect_ids if fallback_task else [])
            if ev_aspects and not (ev_aspects & covered_aspect_ids):
                continue
            for s in ev.supports:
                if s.chunk_id in seen:
                    continue
                seen.add(s.chunk_id)
                chunk_ids.append(s.chunk_id)
        unread_clusters = [c.cluster_id for c in state.corpus_clusters if not c.read]
        pattern_chunk_ids = [cid for entry in state.research_notebook for cid in entry.chunk_ids[:3]]
        for cid in pattern_chunk_ids:
            if cid not in seen:
                seen.add(cid)
                chunk_ids.append(cid)

        if is_deadline or is_last_iter:
            next_action: NextAction = "stop_partial"
        elif grade == "incorrect":
            next_action = "replan"
        elif not high_missing and not aspects_missing and chunk_ids:
            next_action = "synthesize"
        else:
            next_action = "replan"

        evidence_sufficiency = bool(aspects_expected) and not high_missing and bool(chunk_ids)
        suggestions: list[ReplanSuggestion] = []
        if next_action == "replan":
            for aspect in state.aspect_plan.aspects:
                if aspect.status == "covered":
                    continue
                queries = [q for q in aspect.search_hints if q.strip()]
                if not queries:
                    for task in aspect_to_tasks.get(aspect.aspect_id, []):
                        queries.extend(q for q in task.search_queries if q.strip())
                suggested_query = queries[0] if queries else aspect.question
                suggestions.append(
                    ReplanSuggestion(
                        reason=f"Недостаточно доказательств для аспекта: {aspect.question}",
                        suggested_kind="broad_exploration" if aspect.status == "missing" else "fact_search",
                        suggested_query=suggested_query[:500],
                        expected_evidence_type="summary_ok",
                        aspect_ids=[aspect.aspect_id],
                    ),
                )

        return VerificationReport(
            iteration=state.iteration,
            coverage={
                "aspects_expected": aspects_expected,
                "aspects_covered": aspects_covered,
                "aspects_partial": aspects_partial,
                "aspects_missing": aspects_missing,
                "high_priority_missing_aspect_ids": high_missing,
                "pattern_hits_count": len(state.pattern_hits),
                "corpus_clusters_count": len(state.corpus_clusters),
                "corpus_clusters_read": len([c for c in state.corpus_clusters if c.read]),
                "corpus_clusters_unread": unread_clusters,
            },
            evidence_sufficiency=evidence_sufficiency,
            retrieval_grade=grade,
            contradictions=[],
            next_action=next_action,
            replan_suggestions=suggestions,
            final_context_chunk_ids=chunk_ids,
            covered_task_ids=covered_task_ids,
        )

    aspects_expected: list[str] = []
    aspects_covered: list[str] = []
    aspects_missing: list[str] = []

    covered_task_ids: list[str] = []
    covered_set: set[str] = set()
    for t in tasks:
        if t.status == "completed":
            continue
        if t.status == "pending" and t.task_id in blocked_ids:
            # Задача ещё не может выполнить retrieval: без этого шага в aspects_missing
            # верификатор считал «всё покрыто» и отдавал synthesize после первого корня DAG.
            aspects_expected.append(t.goal)
            aspects_missing.append(t.goal)
            continue
        if t.status != "pending":
            continue
        aspects_expected.append(t.goal)
        items = evidence_by_task.get(t.task_id, [])
        covered = _task_is_covered(t, items)
        if covered:
            aspects_covered.append(t.goal)
            covered_task_ids.append(t.task_id)
            covered_set.add(t.task_id)
        else:
            aspects_missing.append(t.goal)

    chunk_ids: list[UUID] = []
    seen: set[UUID] = set()
    for ev in state.scratchpad:
        if ev.task_id not in covered_set:
            continue
        for s in ev.supports:
            if s.chunk_id in seen:
                continue
            seen.add(s.chunk_id)
            chunk_ids.append(s.chunk_id)
    for entry in state.research_notebook:
        for cid in entry.chunk_ids[:3]:
            if cid in seen:
                continue
            seen.add(cid)
            chunk_ids.append(cid)

    if is_deadline or is_last_iter:
        next_action: NextAction = "stop_partial"
    elif grade == "incorrect":
        next_action = "replan"
    elif tasks and not aspects_missing and chunk_ids:
        next_action = "synthesize"
    else:
        next_action = "replan"

    evidence_sufficiency = bool(aspects_expected) and not aspects_missing and bool(chunk_ids)

    suggestions: list[ReplanSuggestion] = []
    if next_action == "replan":
        for t in tasks:
            if t.task_id in covered_set:
                continue
            if t.status == "pending" and t.task_id in blocked_ids:
                continue
            suggested_query = t.search_queries[0] if t.search_queries else None
            suggestions.append(
                ReplanSuggestion(
                    reason=f"Нет доказательств для задачи: {t.goal}",
                    suggested_kind=t.kind,
                    suggested_query=suggested_query,
                    expected_evidence_type=t.expected_evidence_type,
                ),
            )
        if grade == "incorrect" and not suggestions and state.user_query.strip():
            suggestions.append(
                ReplanSuggestion(
                    reason="Поиск не вернул кандидатов по задачам; расширяем запрос.",
                    suggested_kind="broad_exploration",
                    suggested_query=state.user_query.strip()[:500],
                    expected_evidence_type="summary_ok",
                ),
            )

    return VerificationReport(
        iteration=state.iteration,
        coverage={
            "aspects_expected": aspects_expected,
            "aspects_covered": aspects_covered,
            "aspects_missing": aspects_missing,
            "pattern_hits_count": len(state.pattern_hits),
            "corpus_clusters_count": len(state.corpus_clusters),
            "corpus_clusters_read": len([c for c in state.corpus_clusters if c.read]),
        },
        evidence_sufficiency=evidence_sufficiency,
        retrieval_grade=grade,
        contradictions=[],
        next_action=next_action,
        replan_suggestions=suggestions,
        final_context_chunk_ids=chunk_ids,
        covered_task_ids=covered_task_ids,
    )
