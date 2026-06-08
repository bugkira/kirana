"""Санитизация плана deep research: задачи-синтез и мусорные goal."""

from kirana.assistant.deep_research.nodes.planner import _sanitize_plan
from kirana.assistant.deep_research.orchestrator import _append_tasks_from_replan_suggestions
from kirana.assistant.deep_research.schemas import (
    DeepResearchModeOptions,
    Plan,
    ReplanSuggestion,
    ResearchState,
    Task,
)


def test_sanitize_plan_drops_synthesis_shaped_tasks() -> None:
    good = Task(
        task_id="a",
        kind="fact_search",
        goal="Найти в тексте реплики про титул",
        search_queries=["баронесса"],
        expected_evidence_type="quote_required",
        done_when="Есть цитата",
    )
    junk = Task(
        task_id="b",
        kind="broad_exploration",
        goal="Сформулировать окончательный ответ пользователю на основе найденных фактов",
        search_queries=["x"],
        depends_on=["a"],
        expected_evidence_type="summary_ok",
        done_when="Ответ готов",
    )
    plan = Plan(schema_version="v1", tasks=[good, junk])
    out = _sanitize_plan(plan)
    assert len(out.tasks) == 1
    assert out.tasks[0].task_id == "a"
    notes = out.plan_notes or ""
    assert "dropped_synthesis_shaped_tasks=1" in notes


def test_sanitize_plan_drops_replan_echo_goal() -> None:
    bad = Task(
        task_id="u",
        kind="fact_search",
        goal="Нет доказательств для задачи: найти законы",
        search_queries=["закон"],
        expected_evidence_type="quote_required",
        done_when="Есть фрагмент",
    )
    plan = Plan(schema_version="v1", tasks=[bad])
    out = _sanitize_plan(plan)
    assert len(out.tasks) == 0
    notes = out.plan_notes or ""
    assert "dropped_synthesis_shaped_tasks=1" in notes


def test_append_replan_suggestions_goal_from_query_not_reason() -> None:
    state = ResearchState(
        user_query="Почему нельзя врать?",
        options=DeepResearchModeOptions(),
        plan=Plan(
            schema_version="v1",
            tasks=[
                Task(
                    task_id="t1",
                    kind="fact_search",
                    goal="Про баронессу",
                    search_queries=["баронесса"],
                    expected_evidence_type="quote_required",
                    done_when="Ок",
                    status="completed",
                ),
            ],
        ),
        pending_replan_suggestions=[
            ReplanSuggestion(
                reason="Нет доказательств для задачи: что-то длинное и служебное",
                suggested_kind="broad_exploration",
                suggested_query="личное знакомство фон йогурт",
                expected_evidence_type="summary_ok",
            ),
        ],
    )
    n = _append_tasks_from_replan_suggestions(state)
    assert n == 1
    assert not state.pending_replan_suggestions
    assert state.plan is not None
    new_task = state.plan.tasks[-1]
    assert new_task.goal.startswith("Уточняющий поиск по тексту:")
    assert "личное знакомство" in new_task.goal
    assert "Нет доказательств для задачи" not in new_task.goal
