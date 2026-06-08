# src/kirana/fandom_wiki/llm/phase_c_staged.py
"""Вспомогательные функции для staged Phase C (план → секции → лид → инфобокс)."""

from __future__ import annotations

from typing import Any

from kirana.fandom_wiki.llm_schemas import PlannedSectionNode
from kirana.fandom_wiki.schemas import ArticleSectionNode, SourcedClaim


def normalize_plan_intents(nodes: list[PlannedSectionNode]) -> list[PlannedSectionNode]:
    """intent=lead в плане недопустим (лид пишется отдельным шагом) — переносим в biography."""
    out: list[PlannedSectionNode] = []
    for n in nodes:
        new_intent = "biography" if n.intent == "lead" else n.intent
        children = normalize_plan_intents(list(n.children))
        out.append(
            n.model_copy(
                update={
                    "intent": new_intent,
                    "children": children,
                },
            ),
        )
    return out


def dedupe_plan_claim_indices_first_wins(nodes: list[PlannedSectionNode]) -> list[PlannedSectionNode]:
    """Убирает повторы индекса claim в дереве плана: первое вхождение в DFS остаётся, остальные снимаются.

    «Выпавшие» индексы затем подхватывает :func:`merge_unassigned_claim_indices`.
    """
    seen: set[int] = set()

    def walk(node_list: list[PlannedSectionNode]) -> list[PlannedSectionNode]:
        out: list[PlannedSectionNode] = []
        for n in node_list:
            new_indices: list[int] = []
            for i in n.claim_indices:
                if i not in seen:
                    seen.add(i)
                    new_indices.append(i)
            children = walk(list(n.children))
            out.append(n.model_copy(update={"claim_indices": new_indices, "children": children}))
        return out

    return walk(nodes)


def collect_assigned_claim_indices(nodes: list[PlannedSectionNode]) -> set[int]:
    s: set[int] = set()
    for n in nodes:
        s.update(n.claim_indices)
        s |= collect_assigned_claim_indices(list(n.children))
    return s


def _find_first_biography_node(nodes: list[PlannedSectionNode]) -> PlannedSectionNode | None:
    for n in nodes:
        if n.intent == "biography":
            return n
        hit = _find_first_biography_node(list(n.children))
        if hit is not None:
            return hit
    return None


def merge_unassigned_claim_indices(
    roots: list[PlannedSectionNode],
    n_claims: int,
) -> list[PlannedSectionNode]:
    """Каждый индекс 0..n-1 должен встретиться хотя бы раз; недостающие добавляем в biography или custom."""
    assigned = collect_assigned_claim_indices(roots)
    missing = [i for i in range(n_claims) if i not in assigned]
    if not missing:
        return [n.model_copy(deep=True) for n in roots]

    roots_copy = [n.model_copy(deep=True) for n in roots]
    bio = _find_first_biography_node(roots_copy)
    if bio is not None:
        bio.claim_indices = sorted(set(bio.claim_indices) | set(missing))
        return roots_copy

    roots_copy.append(
        PlannedSectionNode(
            intent="custom",
            heading_display="Прочее",
            claim_indices=missing,
            children=[],
        ),
    )
    return roots_copy


def flatten_sections_for_lead_context(sections: list[ArticleSectionNode], level: int = 0) -> str:
    """Склеивает уже написанные секции в один текст для шага «лид в конце»."""
    parts: list[str] = []
    depth = min(2 + max(level, 0), 6)
    hashes = "#" * depth
    for s in sections:
        h = (s.heading_display or s.intent).strip()
        body = (s.body_md or "").strip()
        if body:
            parts.append(f"{hashes} {h}\n{body}")
        sub = flatten_sections_for_lead_context(list(s.children), level + 1)
        if sub.strip():
            parts.append(sub)
    return "\n\n".join(parts).strip()


async def planned_sections_to_article_nodes(
    *,
    planned_roots: list[PlannedSectionNode],
    claims: list[SourcedClaim],
    invoke_section_body: Any,
    path_prefix: str = "",
    rolling_context: str = "",
    max_context_chars: int = 6000,
) -> tuple[list[ArticleSectionNode], str, list[str]]:
    """Обходит дерево плана; для узла с непустым подмножеством claims вызывает invoke_section_body."""
    notes_acc: list[str] = []
    ctx = rolling_context

    async def walk(
        nodes: list[PlannedSectionNode],
        prefix: str,
    ) -> list[ArticleSectionNode]:
        nonlocal ctx
        out: list[ArticleSectionNode] = []
        for pn in nodes:
            label = (pn.heading_display or pn.intent).strip()
            path = f"{prefix} / {label}" if prefix else label
            valid_idx = [i for i in pn.claim_indices if 0 <= i < len(claims)]
            subset = [claims[i] for i in valid_idx]

            body_md = ""
            if subset:
                resp = await invoke_section_body(
                    path=path,
                    intent=pn.intent,
                    heading_display=pn.heading_display,
                    claims_subset=subset,
                    claim_indices=valid_idx,
                    context_tail=ctx[-max_context_chars:] if len(ctx) > max_context_chars else ctx,
                )
                body_md = (resp.body_md or "").strip()
                if resp.build_notes and resp.build_notes.strip():
                    notes_acc.append(f"[{path}] {resp.build_notes.strip()}")

            children_nodes = await walk(list(pn.children), path)
            if body_md or children_nodes:
                out.append(
                    ArticleSectionNode(
                        intent=pn.intent,
                        heading_display=pn.heading_display,
                        body_md=body_md,
                        children=children_nodes,
                    ),
                )
            if body_md:
                chunk = f"### {path}\n{body_md}\n"
                ctx = (ctx + "\n\n" + chunk).strip()
                if len(ctx) > max_context_chars * 2:
                    ctx = ctx[-(max_context_chars * 2) :]

        return out

    built = await walk(planned_roots, path_prefix)
    return built, ctx, notes_acc
