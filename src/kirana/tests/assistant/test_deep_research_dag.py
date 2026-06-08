from kirana.assistant.deep_research.dag import (
    build_task_index,
    deps_satisfied,
    invalidate_retrieval_cache_if_queries_changed,
    normalized_search_queries_frozen,
    partition_pending,
    plan_snapshots_to_dot,
    plan_snapshots_to_graph_json,
    plan_to_dot,
    plan_to_graph_json,
    topological_sort_tasks,
)
from kirana.assistant.deep_research.schemas import Plan, ResearchState, RetrievalResult, Task


def _task(
    task_id: str,
    *,
    depends_on: list[str] | None = None,
    status: str = "pending",
    queries: list[str] | None = None,
    goal: str | None = None,
) -> Task:
    return Task(
        task_id=task_id,
        kind="fact_search",
        goal=goal if goal is not None else f"g-{task_id}",
        search_queries=queries or [f"q-{task_id}"],
        depends_on=depends_on or [],
        expected_evidence_type="summary_ok",
        done_when="d",
        status=status,  # type: ignore[arg-type]
    )


def test_partition_blocked_until_parent_completed() -> None:
    t1 = _task("t1")
    t2 = _task("t2", depends_on=["t1"])
    plan = Plan(tasks=[t1, t2])
    eligible, blocked = partition_pending(plan)
    assert [t.task_id for t in eligible] == ["t1"]
    assert [t.task_id for t in blocked] == ["t2"]

    t1_done = _task("t1", status="completed")
    t2_wait = _task("t2", depends_on=["t1"])
    plan2 = Plan(tasks=[t1_done, t2_wait])
    el2, bl2 = partition_pending(plan2)
    assert [t.task_id for t in el2] == ["t2"]
    assert bl2 == []


def test_deps_satisfied_unknown_dep_blocks() -> None:
    t1 = _task("t1")
    idx = build_task_index(Plan(tasks=[t1]))
    t_bad = _task("x", depends_on=["nonexistent"])
    assert deps_satisfied(t_bad, idx) is False


def test_topological_order_chain() -> None:
    t1 = _task("a")
    t2 = _task("b", depends_on=["a"])
    t3 = _task("c", depends_on=["b"])
    ordered = topological_sort_tasks([t3, t1, t2])
    assert [t.task_id for t in ordered] == ["a", "b", "c"]


def test_topological_cycle_fallback_returns_input_order() -> None:
    t1 = _task("x1", depends_on=["x2"])
    t2 = _task("x2", depends_on=["x1"])
    ordered = topological_sort_tasks([t1, t2])
    assert ordered == [t1, t2]


def test_invalidate_retrieval_cache_when_queries_change() -> None:
    old = Plan(tasks=[_task("t1", queries=["old q"])])
    new = Plan(tasks=[_task("t1", queries=["new q"])])
    state = ResearchState(
        user_query="u",
        retrieval_cache={
            "t1": RetrievalResult(task_id="t1", query="", candidates=[]),
            "keep": RetrievalResult(task_id="keep", query="", candidates=[]),
        },
    )
    invalidate_retrieval_cache_if_queries_changed(state, old, new)
    assert "t1" not in state.retrieval_cache
    assert "keep" in state.retrieval_cache


def test_no_invalidate_when_queries_same_normalized() -> None:
    q = "Hello"
    old = Plan(tasks=[_task("t1", queries=[q])])
    new = Plan(tasks=[_task("t1", queries=[q])])
    state = ResearchState(user_query="u", retrieval_cache={"t1": RetrievalResult(task_id="t1", query="", candidates=[])})
    invalidate_retrieval_cache_if_queries_changed(state, old, new)
    assert "t1" in state.retrieval_cache


def test_plan_to_graph_json_edges_follow_depends_on() -> None:
    t1 = _task("root")
    t2 = _task("child", depends_on=["root"])
    data = plan_to_graph_json(Plan(tasks=[t1, t2]))
    assert data["schema_version"] == "v1"
    assert len(data["nodes"]) == 2
    assert data["edges"] == [{"from_task_id": "root", "to_task_id": "child"}]


def test_plan_to_dot_contains_nodes_and_edges() -> None:
    t1 = _task("a")
    t2 = _task("b", depends_on=["a"])
    dot = plan_to_dot(Plan(tasks=[t1, t2]), graph_id="g_test", title="t")
    assert "digraph g_test" in dot
    assert '"a" -> "b"' in dot
    assert "fact_search" in dot


def test_plan_to_dot_empty_plan() -> None:
    dot = plan_to_dot(None)
    assert "digraph dr_plan" in dot
    assert "_empty" in dot


def test_plan_to_dot_wraps_long_goal() -> None:
    goal = " ".join([f"word{n:02d}" for n in range(50)])
    t = _task("z1", goal=goal)
    dot = plan_to_dot(Plan(tasks=[t]), goal_wrap_width=14, goal_max_lines=30)
    assert dot.count("\\n") >= 6


def test_plan_to_dot_includes_footnote() -> None:
    t = _task("a")
    dot = plan_to_dot(Plan(tasks=[t]), footnote="Пояснение для читателя.")
    assert "Пояснение" in dot


def test_plan_snapshots_to_dot_clusters_and_prefixes() -> None:
    t1 = _task("T1", status="pending")
    t2 = _task("T2", depends_on=["T1"])
    p0 = Plan(tasks=[t1, t2])
    t1d = _task("T1", status="completed")
    t2d = _task("T2", depends_on=["T1"])
    p1 = Plan(tasks=[t1d, t2d])
    dot = plan_snapshots_to_dot([("iter00", 0, p0), ("iter01", 1, p1)])
    assert "layout=neato" in dot
    assert "pin=true" in dot
    assert "iter00__T1" in dot
    assert "iter01__T1" in dot
    assert "dr_plan_status_legend" in dot
    assert "neato -n2" in dot


def test_plan_snapshots_to_graph_json_merged_schema() -> None:
    t1 = _task("a")
    data = plan_snapshots_to_graph_json([("iter00", 0, Plan(tasks=[t1]))])
    assert data["schema_version"] == "v1_merged_trace"
    assert len(data["snapshots"]) == 1
    assert data["snapshots"][0]["tag"] == "iter00"
