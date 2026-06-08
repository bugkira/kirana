"""DAG helpers for deep research: depends_on, eligible vs blocked pending, topo sort."""

# ruff: noqa: TCH001 — Plan/Task/ResearchState нужны в сигнатурах и в рантайме для типизации pydantic-моделей

from __future__ import annotations

import heapq
import logging
import re
import unicodedata
from collections import defaultdict
from typing import Any

from kirana.assistant.deep_research.schemas import Plan, ResearchState, Task

logger = logging.getLogger(__name__)


def normalize_search_query(q: str) -> str:
    q = unicodedata.normalize("NFKC", q)
    q = q.casefold()
    return re.sub(r"\s+", " ", q).strip()


def normalized_search_queries_frozen(task: Task) -> frozenset[str]:
    out: set[str] = set()
    for raw in task.search_queries:
        nq = normalize_search_query(raw)
        if nq:
            out.add(nq)
    return frozenset(out)


def build_task_index(plan: Plan | None) -> dict[str, Task]:
    if not plan:
        return {}
    return {t.task_id: t for t in plan.tasks}


def deps_satisfied(task: Task, task_by_id: dict[str, Task]) -> bool:
    """Все родители из ``depends_on`` есть в плане и в статусе ``completed``.

    Если ``task_id`` из ``depends_on`` отсутствует в плане — это неконсистентный план (ошибка
    планировщика или рассинхрон после replan): логируем предупреждение и возвращаем ``False``,
    задача остаётся заблокированной (retrieval для неё не запускается).

    Родители в ``failed`` / ``skipped`` никогда не становятся ``completed`` — дочерние задачи
    остаются заблокированными, пока политика по этим статусам не изменится.
    """
    for dep_id in task.depends_on:
        parent = task_by_id.get(dep_id)
        if parent is None:
            logger.warning(
                "План неконсистентен: task=%s ссылается depends_on=%s, но такой задачи нет в плане; "
                "зависимость считается невыполненной, retrieval не пойдёт",
                task.task_id,
                dep_id,
            )
            return False
        if parent.status != "completed":
            return False
    return True


def blocked_pending_reasons(plan: Plan | None) -> list[dict[str, object]]:
    """Диагностика blocked pending задач.

    Возвращает список словарей (для trace/audit): какие pending заблокированы и почему.
    """
    if not plan:
        return []
    task_by_id = build_task_index(plan)
    out: list[dict[str, object]] = []
    for t in plan.tasks:
        if t.status != "pending":
            continue
        missing: list[str] = []
        not_completed: list[dict[str, str]] = []
        for dep_id in t.depends_on:
            parent = task_by_id.get(dep_id)
            if parent is None:
                missing.append(dep_id)
            elif parent.status != "completed":
                not_completed.append({"task_id": dep_id, "status": parent.status})
        if missing or not_completed:
            out.append(
                {
                    "task_id": t.task_id,
                    "goal": t.goal,
                    "missing_dep_ids": missing,
                    "deps_not_completed": not_completed,
                },
            )
    return out


def partition_pending(plan: Plan | None) -> tuple[list[Task], list[Task]]:
    """Split pending tasks into (eligible, blocked) for current plan."""
    if not plan:
        return [], []
    task_by_id = build_task_index(plan)
    pending = [t for t in plan.tasks if t.status == "pending"]
    eligible: list[Task] = []
    blocked: list[Task] = []
    for t in pending:
        if deps_satisfied(t, task_by_id):
            eligible.append(t)
        else:
            blocked.append(t)
    return eligible, blocked


def is_blocked_pending(task: Task, task_by_id: dict[str, Task]) -> bool:
    return task.status == "pending" and not deps_satisfied(task, task_by_id)


def topological_sort_tasks(tasks: list[Task]) -> list[Task]:
    """Topo order among `tasks` using only edges dep→task where both ends are in the list.

    On cycle, log and return tasks in original order.
    """
    if len(tasks) <= 1:
        return list(tasks)

    id_set = {t.task_id for t in tasks}
    children: dict[str, list[str]] = defaultdict(list)
    indegree: dict[str, int] = {t.task_id: 0 for t in tasks}

    for t in tasks:
        for dep_id in t.depends_on:
            if dep_id in id_set:
                children[dep_id].append(t.task_id)
                indegree[t.task_id] += 1

    heap = [tid for tid, deg in indegree.items() if deg == 0]
    heapq.heapify(heap)
    order_ids: list[str] = []

    while heap:
        u = heapq.heappop(heap)
        order_ids.append(u)
        for v in sorted(children[u]):
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(heap, v)

    if len(order_ids) != len(tasks):
        logger.warning("topological_sort_tasks: cycle among eligible tasks; using input order")
        return list(tasks)

    id_to_task = {t.task_id: t for t in tasks}
    return [id_to_task[i] for i in order_ids]


def invalidate_retrieval_cache_if_queries_changed(
    state: ResearchState,
    old_plan: Plan | None,
    new_plan: Plan | None,
) -> None:
    """Drop retrieval_cache entries when the same task_id gets a different query set after replan."""
    if old_plan is None or new_plan is None:
        return
    old_queries = {t.task_id: normalized_search_queries_frozen(t) for t in old_plan.tasks}
    for t in new_plan.tasks:
        if t.task_id not in old_queries:
            continue
        if old_queries[t.task_id] != normalized_search_queries_frozen(t):
            state.retrieval_cache.pop(t.task_id, None)


def _preview_text(s: str, *, max_len: int = 240) -> str:
    t = " ".join(str(s).split())
    if len(t) <= max_len:
        return t
    return f"{t[: max_len - 1]}…"


def _dot_escape_line(s: str) -> str:
    """Экранирование одной строки для Graphviz в двойных кавычках (без обрезки)."""
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def _wrap_words_to_lines(text: str, *, width: int, max_lines: int) -> list[str]:
    """Перенос по словам; при нехватке строк последняя дополняется многоточием."""
    words = " ".join(str(text).split()).split()
    if not words:
        return []
    lines: list[str] = []
    i = 0
    while i < len(words) and len(lines) < max_lines:
        line_words: list[str] = []
        line_len = 0
        while i < len(words):
            w = words[i]
            extra = len(w) + (1 if line_words else 0)
            if line_words and line_len + extra > width:
                break
            line_words.append(w)
            line_len += extra
            i += 1
        lines.append(" ".join(line_words))
    if i < len(words) and lines:
        last = lines[-1]
        if not last.endswith("…"):
            lines[-1] = f"{last}…"
    return lines


def _dot_multiline_label(parts: list[str]) -> str:
    """Собрать ``label=`` для Graphviz: части уже по строкам, между ними перевод строки."""
    return "\\n".join(_dot_escape_line(p) for p in parts)


def _dot_qid(task_id: str) -> str:
    return '"' + str(task_id).replace("\\", "\\\\").replace('"', '\\"') + '"'


_DOT_NODE_ID_DISPLAY_MAX = 36


_STATUS_FILL: dict[str, str] = {
    "pending": "#ffd54f",
    "running": "#42a5f5",
    "completed": "#66bb6a",
    "failed": "#ef5350",
    "skipped": "#b0bec5",
}


def plan_to_graph_json(plan: Plan | None) -> dict[str, Any]:
    """Сериализация DAG задач планировщика (ребро: ``from`` завершённая задача -> ``to`` зависимая).

    Удобно для внешних инструментов (TikZ, D3, Mermaid) без Graphviz.
    """
    if plan is None:
        return {"schema_version": "v1", "nodes": [], "edges": []}
    nodes: list[dict[str, Any]] = [
        {
            "task_id": t.task_id,
            "kind": t.kind,
            "status": t.status,
            "priority": t.priority,
            "depends_on": list(t.depends_on),
            "goal_preview": _preview_text(t.goal, max_len=400),
        }
        for t in plan.tasks
    ]
    edges: list[dict[str, str]] = [
        {"from_task_id": dep_id, "to_task_id": t.task_id} for t in plan.tasks for dep_id in t.depends_on
    ]
    return {"schema_version": plan.schema_version, "nodes": nodes, "edges": edges}


def _safe_snapshot_key(tag: str) -> str:
    t = "".join(ch if ch.isalnum() else "_" for ch in str(tag)).strip("_")
    return t or "snap"


def _merged_snapshot_node_id(tag: str, task_id: str) -> str:
    return f"{_safe_snapshot_key(tag)}__{task_id}"


_MERGED_NEATO_COL_W = 320.0
_MERGED_NEATO_ROW_H = 72.0
_MERGED_NEATO_BAND_GAP = 100.0
_MERGED_NEATO_LEFT = 56.0
_MERGED_NEATO_TOP = 88.0
_MERGED_NEATO_TAG_ROW = 52.0
_MERGED_NEATO_LEGEND_GAP = 56.0


def _merged_task_layers(plan: Plan) -> dict[str, int]:
    """Слой узла = длина самого длинного пути от любого корня (``depends_on`` пуст)."""
    order = topological_sort_tasks(plan.tasks)
    layer: dict[str, int] = {}
    for t in order:
        if not t.depends_on:
            layer[t.task_id] = 0
        else:
            known = [layer[d] for d in t.depends_on if d in layer]
            layer[t.task_id] = 1 + max(known) if known else 0
    return layer


def _merged_plan_legend_neato_at(pos_x: float, pos_y: float) -> list[str]:
    cells = "".join(
        f'<TD BGCOLOR="{bg}" cellpadding="5">'
        f'<FONT FACE="Helvetica" POINT-SIZE="11">{_dot_escape_line(label)}</FONT></TD>'
        for label, bg in (
            ("completed", _STATUS_FILL["completed"]),
            ("pending", _STATUS_FILL["pending"]),
            ("running", _STATUS_FILL["running"]),
            ("failed", _STATUS_FILL["failed"]),
            ("skipped", _STATUS_FILL["skipped"]),
        )
    )
    px = f"{pos_x:.2f}"
    py = f"{pos_y:.2f}"
    return [
        f'  dr_plan_status_legend [shape=plaintext, margin=0.12, pos="{px},{py}!", pin=true,',
        "    label=<",
        '      <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="8" BGCOLOR="#fafafa">',
        f"        <TR>{cells}</TR>",
        "      </TABLE>",
        "    >];",
    ]


def _merged_neato_emit_snapshot_band(
    tag: str,
    plan: Plan,
    *,
    y_start: float,
    goal_wrap_width: int,
    goal_max_lines: int,
) -> tuple[list[str], float]:
    """Одна полоса снимка: заголовок, узлы с ``pos``, рёбра. Возвращает строки и ``y`` после полосы."""
    out: list[str] = []
    layer_by_id = _merged_task_layers(plan)
    by_layer: defaultdict[int, list[str]] = defaultdict(list)
    for t in plan.tasks:
        by_layer[layer_by_id[t.task_id]].append(t.task_id)
    for lv in by_layer:
        by_layer[lv].sort(key=str)
    max_layer = max(by_layer, default=0)
    max_rows = max((len(by_layer[lv]) for lv in by_layer), default=1)
    row_step = max(_MERGED_NEATO_ROW_H, 28.0 + float(goal_max_lines) * 16.5)

    sk = _safe_snapshot_key(tag)
    lx = _MERGED_NEATO_LEFT + 4.0
    ly = y_start + 12.0
    out.append(
        f'  __tag_{sk} [shape=plaintext, fontsize=11, fontname="Helvetica", '
        f'pos="{lx:.2f},{ly:.2f}!", pin=true, label="{_dot_escape_line(tag)}"];',
    )
    y_body = y_start + _MERGED_NEATO_TAG_ROW
    for lv in range(max_layer + 1):
        ids = by_layer.get(lv, [])
        for r, tid in enumerate(ids):
            mid = _merged_snapshot_node_id(tag, tid)
            nid = _dot_qid(mid)
            x = _MERGED_NEATO_LEFT + lv * _MERGED_NEATO_COL_W
            yy = y_body + r * row_step
            task_row = next(tt for tt in plan.tasks if tt.task_id == tid)
            fill = _STATUS_FILL.get(str(task_row.status), "#ffffff")
            gid = str(task_row.task_id).replace("\\", "\\\\").replace('"', '\\"')
            if len(gid) > _DOT_NODE_ID_DISPLAY_MAX:
                gid = f"{gid[: _DOT_NODE_ID_DISPLAY_MAX - 3]}…"
            goal_lines = _wrap_words_to_lines(task_row.goal, width=goal_wrap_width, max_lines=goal_max_lines)
            label_parts = [gid, str(task_row.kind), str(task_row.status), *goal_lines]
            lbl = _dot_multiline_label(label_parts)
            out.append(
                f'  {nid} [shape=box, style="filled,rounded", fillcolor="{fill}", color="#263238", '
                f'margin="0.28,0.18", penwidth=1.05, pos="{x:.2f},{yy:.2f}!", pin=true, label="{lbl}"];',
            )
    for t in plan.tasks:
        for dep_id in t.depends_on:
            a = _dot_qid(_merged_snapshot_node_id(tag, dep_id))
            b = _dot_qid(_merged_snapshot_node_id(tag, t.task_id))
            out.append(f"  {a} -> {b};")
    y_after = y_body + max_rows * row_step + 44.0 + _MERGED_NEATO_BAND_GAP
    return out, y_after


def plan_snapshots_to_graph_json(
    snapshots: list[tuple[str, int | None, Plan | None]],
) -> dict[str, Any]:
    """Несколько снимков плана подряд (итерации DR): для внешних визуализаторов без Graphviz."""
    out: list[dict[str, Any]] = []
    for tag, iteration, plan in snapshots:
        if plan is None or not plan.tasks:
            continue
        g = plan_to_graph_json(plan)
        out.append(
            {
                "tag": tag,
                "iteration": iteration,
                "schema_version": g["schema_version"],
                "nodes": g["nodes"],
                "edges": g["edges"],
            },
        )
    return {"schema_version": "v1_merged_trace", "snapshots": out}


def plan_snapshots_to_dot(
    snapshots: list[tuple[str, int | None, Plan | None]],
    *,
    graph_id: str = "dr_plan_merged",
    title: str | None = None,
    footnote: str | None = None,
    goal_wrap_width: int = 44,
    goal_max_lines: int = 5,
) -> str:
    """Объединённый граф снимков плана: **фиксированные координаты** + ``layout=neato``.

    Рендер: ``neato -n2 -Tpng file.dot -o file.png`` (или ``-Tsvg``). Обычный ``dot`` здесь
    не используется: вложенные кластеры и «склейочные» невидимые рёбра давали артефакты рангов.

    Итерации идут **сверху вниз** отдельными горизонтальными полосами; внутри полосы слой
    растёт слева направо по длине пути от корней. Узлы: ``{tag}__{task_id}``.
    """
    prepared = [(tag, it, p) for tag, it, p in snapshots if p is not None and p.tasks]
    safe_gid = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in graph_id) or "dr_plan_merged"
    if not prepared:
        lines: list[str] = [
            f"digraph {safe_gid} {{",
            "  graph [layout=dot, rankdir=TB];",
            '  _empty [label="(нет снимков плана)", shape=note, style=filled, fillcolor="#f5f5f5"];',
            "}",
        ]
        return "\n".join(lines)

    graph_attrs = [
        "layout=neato",
        "overlap=false",
        "splines=spline",
        'bgcolor="#fcfcfc"',
        "margin=0.2",
        "fontsize=10",
    ]
    graph_label_lines = []
    if title:
        graph_label_lines.extend(_wrap_words_to_lines(title, width=88, max_lines=4))
    if footnote:
        graph_label_lines.append("")
        graph_label_lines.extend(_wrap_words_to_lines(footnote, width=88, max_lines=10))
    if graph_label_lines:
        gl = _dot_multiline_label(graph_label_lines)
        graph_attrs.append(f'label="{gl}"')
        graph_attrs.append("labelloc=t")

    lines = [
        "# merged deep-research plan: neato -n2 -Tpng (or -Tsvg) THIS_FILE.dot -o OUT.png",
        f"digraph {safe_gid} {{",
        f'  graph [{", ".join(graph_attrs)}];',
        '  node [fontname="Helvetica", fontsize=9];',
        "  edge [arrowsize=0.75];",
    ]

    y_cursor = _MERGED_NEATO_TOP
    if graph_label_lines:
        y_cursor += 72.0

    for tag, _it, plan in prepared:
        assert plan is not None
        band_lines, y_cursor = _merged_neato_emit_snapshot_band(
            tag,
            plan,
            y_start=y_cursor,
            goal_wrap_width=goal_wrap_width,
            goal_max_lines=goal_max_lines,
        )
        lines.extend(band_lines)

    legend_y = y_cursor + _MERGED_NEATO_LEGEND_GAP
    lines.extend(_merged_plan_legend_neato_at(_MERGED_NEATO_LEFT, legend_y))
    lines.append("}")
    return "\n".join(lines)


def plan_to_dot(
    plan: Plan | None,
    *,
    graph_id: str = "dr_plan",
    title: str | None = None,
    footnote: str | None = None,
    goal_wrap_width: int = 46,
    goal_max_lines: int = 10,
) -> str:
    """Graphviz DOT: узлы --- задачи, рёбра --- ``depends_on`` (родитель -> потомок).

    Пишется в каталог аудита оркестратором (``deep_research_<run_id>.plan_dag_*.dot``),
    если аудит включён. Рендер: ``dot -Tpng -O file.dot``.

    Цели задач переносятся по словам (``goal_wrap_width`` / ``goal_max_lines``), чтобы подписи
    помещались в ячейки без однострочного обрезания. ``footnote`` выводится под заголовком графа.
    """
    safe_gid = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in graph_id) or "dr_plan"
    lines: list[str] = [
        f"digraph {safe_gid} {{",
        "  rankdir=LR;",
        "  nodesep=0.35;",
        "  ranksep=0.55;",
        "  edge [arrowsize=0.8];",
        '  node [fontname="Helvetica", fontsize=9];',
    ]
    graph_label_lines: list[str] = []
    if title:
        graph_label_lines.extend(_wrap_words_to_lines(title, width=72, max_lines=4))
    if footnote:
        graph_label_lines.append("")
        graph_label_lines.extend(_wrap_words_to_lines(footnote, width=72, max_lines=6))
    if graph_label_lines:
        gl = _dot_multiline_label(graph_label_lines)
        lines.append(f'  graph [label="{gl}", labelloc=t, fontsize=10];')
    if plan is None or not plan.tasks:
        lines.append('  _empty [label="(пустой план)", shape=note, style=filled, fillcolor="#f5f5f5"];')
        lines.append("}")
        return "\n".join(lines)

    for t in plan.tasks:
        nid = _dot_qid(t.task_id)
        fill = _STATUS_FILL.get(str(t.status), "#ffffff")
        gid = str(t.task_id).replace("\\", "\\\\").replace('"', '\\"')
        if len(gid) > _DOT_NODE_ID_DISPLAY_MAX:
            gid = f"{gid[: _DOT_NODE_ID_DISPLAY_MAX - 3]}…"
        goal_lines = _wrap_words_to_lines(t.goal, width=goal_wrap_width, max_lines=goal_max_lines)
        label_parts = [gid, str(t.kind), str(t.status), *goal_lines]
        lbl = _dot_multiline_label(label_parts)
        lines.append(
            f'  {nid} [shape=box, style="filled,rounded", fillcolor="{fill}", color="#263238", '
            f'penwidth=1.0, label="{lbl}"];',
        )
    lines.extend(
        f"  {_dot_qid(dep_id)} -> {_dot_qid(t.task_id)};" for t in plan.tasks for dep_id in t.depends_on
    )
    lines.append("}")
    return "\n".join(lines)
