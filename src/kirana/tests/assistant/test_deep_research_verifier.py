import time
from uuid import uuid4

import pytest

from kirana.assistant.deep_research.nodes.verifier import infer_retrieval_grade, verify_state
from kirana.assistant.deep_research.schemas import (
    AspectItem,
    AspectPlan,
    DeepResearchModeOptions,
    EvidenceItem,
    Plan,
    ResearchState,
    RetrievalResult,
    RetrievedChunk,
    SupportItem,
    Task,
)


def _task(
    task_id: str,
    *,
    evidence: str = "summary_ok",
    status: str = "pending",
) -> Task:
    return Task(
        task_id=task_id,
        kind="fact_search",
        goal=f"goal-{task_id}",
        search_queries=[f"q-{task_id}"],
        aspect_ids=[task_id],
        expected_evidence_type=evidence,  # type: ignore[arg-type]
        done_when="done",
        status=status,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio()
async def test_verify_quote_required_not_covered_without_quote() -> None:
    cid = uuid4()
    t = _task("t1", evidence="quote_required")
    plan = Plan(tasks=[t])
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c1",
        claim="c",
        confidence=0.8,
        supports=[SupportItem(chunk_id=cid, exact_quote=None, relevance_note="n")],
    )
    state = ResearchState(
        user_query="user q",
        options=DeepResearchModeOptions(max_iterations=3),
        plan=plan,
        scratchpad=[ev],
    )
    rep = await verify_state(state=state, started_at_monotonic=time.monotonic())
    assert "t1" not in rep.covered_task_ids
    assert rep.next_action == "replan"


@pytest.mark.asyncio()
async def test_verify_quote_required_covered_with_quote() -> None:
    cid = uuid4()
    t = _task("t1", evidence="quote_required")
    plan = Plan(tasks=[t])
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c1",
        claim="c",
        confidence=0.8,
        supports=[SupportItem(chunk_id=cid, exact_quote="x", relevance_note="n")],
    )
    state = ResearchState(
        user_query="user q",
        options=DeepResearchModeOptions(max_iterations=3),
        plan=plan,
        scratchpad=[ev],
        retrieval_cache={
            "t1": RetrievalResult(
                task_id="t1",
                query="",
                candidates=[
                    RetrievedChunk(chunk_id=cid, score=0.9),
                    RetrievedChunk(chunk_id=uuid4(), score=0.8),
                ],
            ),
        },
    )
    rep = await verify_state(state=state, started_at_monotonic=time.monotonic())
    assert rep.covered_task_ids == ["t1"]
    assert rep.next_action == "synthesize"


@pytest.mark.asyncio()
async def test_verify_aspect_plan_requires_high_priority_coverage() -> None:
    cid = uuid4()
    t1 = _task("nature")
    t2 = _task("constraints")
    state = ResearchState(
        user_query="Кто такие дэймосы?",
        options=DeepResearchModeOptions(max_iterations=3),
        plan=Plan(tasks=[t1, t2]),
        aspect_plan=AspectPlan(
            aspects=[
                AspectItem(aspect_id="nature", question="Что такое дэймосы?", importance="high"),
                AspectItem(aspect_id="constraints", question="Какие есть оковы?", importance="high"),
            ],
        ),
        scratchpad=[
            EvidenceItem(
                task_id="nature",
                claim_id="c1",
                claim="Дэймос — древнее существо.",
                confidence=0.8,
                supports=[SupportItem(chunk_id=cid, relevance_note="n")],
                aspect_ids=["nature"],
            ),
        ],
        retrieval_cache={
            "nature": RetrievalResult(task_id="nature", query="", candidates=[RetrievedChunk(chunk_id=cid)]),
            "constraints": RetrievalResult(task_id="constraints", query="", candidates=[]),
        },
    )

    rep = await verify_state(state=state, started_at_monotonic=time.monotonic())

    assert rep.next_action == "replan"
    assert rep.coverage["aspects_covered"] == ["Что такое дэймосы?"]
    assert rep.coverage["aspects_missing"] == ["Какие есть оковы?"]
    assert rep.replan_suggestions[0].aspect_ids == ["constraints"]


@pytest.mark.asyncio()
async def test_verify_aspect_plan_synthesizes_when_all_high_aspects_covered() -> None:
    c1, c2 = uuid4(), uuid4()
    t1 = _task("nature")
    t2 = _task("constraints")
    state = ResearchState(
        user_query="Кто такие дэймосы?",
        options=DeepResearchModeOptions(max_iterations=3),
        plan=Plan(tasks=[t1, t2]),
        aspect_plan=AspectPlan(
            aspects=[
                AspectItem(aspect_id="nature", question="Что такое дэймосы?", importance="high"),
                AspectItem(aspect_id="constraints", question="Какие есть оковы?", importance="high"),
            ],
        ),
        scratchpad=[
            EvidenceItem(
                task_id="nature",
                claim_id="c1",
                claim="Дэймос — древнее существо.",
                confidence=0.8,
                supports=[SupportItem(chunk_id=c1, relevance_note="n")],
                aspect_ids=["nature"],
            ),
            EvidenceItem(
                task_id="constraints",
                claim_id="c2",
                claim="Дэймос может быть скован оковами.",
                confidence=0.8,
                supports=[SupportItem(chunk_id=c2, relevance_note="n")],
                aspect_ids=["constraints"],
            ),
        ],
        retrieval_cache={
            "nature": RetrievalResult(task_id="nature", query="", candidates=[RetrievedChunk(chunk_id=c1)]),
            "constraints": RetrievalResult(task_id="constraints", query="", candidates=[RetrievedChunk(chunk_id=c2)]),
        },
    )

    rep = await verify_state(state=state, started_at_monotonic=time.monotonic())

    assert rep.next_action == "synthesize"
    assert state.aspect_plan is not None
    assert [a.status for a in state.aspect_plan.aspects] == ["covered", "covered"]
    assert rep.final_context_chunk_ids == [c1, c2]


@pytest.mark.asyncio()
async def test_verify_summary_ok_covered_with_support_no_quote() -> None:
    cid = uuid4()
    t = _task("t1", evidence="summary_ok")
    plan = Plan(tasks=[t])
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c1",
        claim="c",
        confidence=0.8,
        supports=[SupportItem(chunk_id=cid, exact_quote=None, relevance_note="n")],
    )
    state = ResearchState(
        user_query="user q",
        options=DeepResearchModeOptions(max_iterations=3),
        plan=plan,
        scratchpad=[ev],
        retrieval_cache={
            "t1": RetrievalResult(
                task_id="t1",
                query="",
                candidates=[
                    RetrievedChunk(chunk_id=cid, score=0.9),
                    RetrievedChunk(chunk_id=uuid4(), score=0.8),
                ],
            ),
        },
    )
    rep = await verify_state(state=state, started_at_monotonic=time.monotonic())
    assert rep.covered_task_ids == ["t1"]
    assert rep.next_action == "synthesize"


@pytest.mark.asyncio()
async def test_verify_blocked_dag_child_prevents_premature_synthesize() -> None:
    """Корень покрыт evidence, дочерняя задача ещё в blocked — нельзя сразу synthesize."""
    cid = uuid4()
    t1 = _task("t1", evidence="summary_ok", status="pending")
    t2 = Task(
        task_id="t2",
        kind="fact_search",
        goal="goal-t2",
        search_queries=["q-t2"],
        depends_on=["t1"],
        expected_evidence_type="summary_ok",
        done_when="d",
        status="pending",
    )
    plan = Plan(tasks=[t1, t2])
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c1",
        claim="c",
        confidence=0.8,
        supports=[SupportItem(chunk_id=cid, exact_quote=None, relevance_note="n")],
    )
    state = ResearchState(
        user_query="user q",
        options=DeepResearchModeOptions(max_iterations=3),
        plan=plan,
        scratchpad=[ev],
        retrieval_cache={
            "t1": RetrievalResult(
                task_id="t1",
                query="",
                candidates=[RetrievedChunk(chunk_id=cid, score=0.9)],
            ),
        },
    )
    rep = await verify_state(state=state, started_at_monotonic=time.monotonic())
    assert rep.covered_task_ids == ["t1"]
    assert rep.next_action == "replan"
    assert "goal-t2" in rep.coverage["aspects_missing"]
    assert not rep.replan_suggestions


def test_infer_retrieval_grade_incorrect_when_all_empty() -> None:
    t = _task("t1")
    state = ResearchState(
        user_query="q",
        plan=Plan(tasks=[t]),
        retrieval_cache={"t1": RetrievalResult(task_id="t1", query="", candidates=[])},
    )
    assert infer_retrieval_grade(state) == "incorrect"


def test_infer_retrieval_grade_correct_when_single_chunk() -> None:
    c1 = uuid4()
    t = _task("t1")
    state = ResearchState(
        user_query="q",
        plan=Plan(tasks=[t]),
        retrieval_cache={
            "t1": RetrievalResult(
                task_id="t1",
                query="",
                candidates=[RetrievedChunk(chunk_id=c1)],
            ),
        },
    )
    assert infer_retrieval_grade(state) == "correct"


def test_infer_retrieval_grade_ambiguous_when_partial_empty_retrieval() -> None:
    c1 = uuid4()
    t1, t2 = _task("t1"), _task("t2")
    state = ResearchState(
        user_query="q",
        plan=Plan(tasks=[t1, t2]),
        retrieval_cache={
            "t1": RetrievalResult(task_id="t1", query="", candidates=[RetrievedChunk(chunk_id=c1)]),
            "t2": RetrievalResult(task_id="t2", query="", candidates=[]),
        },
    )
    assert infer_retrieval_grade(state) == "ambiguous"


def test_infer_retrieval_grade_not_incorrect_when_child_blocked_without_cache() -> None:
    """t2 ждёт t1; у t2 нет кэша — грейд считается только по eligible (t1), не incorrect из-за t2."""
    c1 = uuid4()
    t1 = _task("t1")
    t2 = Task(
        task_id="t2",
        kind="fact_search",
        goal="g2",
        search_queries=["q2"],
        depends_on=["t1"],
        expected_evidence_type="summary_ok",
        done_when="d",
        status="pending",
    )
    state = ResearchState(
        user_query="q",
        plan=Plan(tasks=[t1, t2]),
        retrieval_cache={
            "t1": RetrievalResult(task_id="t1", query="", candidates=[RetrievedChunk(chunk_id=c1)]),
        },
    )
    assert infer_retrieval_grade(state) == "correct"


def test_infer_retrieval_grade_incorrect_when_eligible_child_has_empty_cache() -> None:
    t1 = _task("t1", status="completed")
    t2 = Task(
        task_id="t2",
        kind="fact_search",
        goal="g2",
        search_queries=["q2"],
        depends_on=["t1"],
        expected_evidence_type="summary_ok",
        done_when="d",
        status="pending",
    )
    state = ResearchState(
        user_query="q",
        plan=Plan(tasks=[t1, t2]),
        retrieval_cache={"t2": RetrievalResult(task_id="t2", query="", candidates=[])},
    )
    assert infer_retrieval_grade(state) == "incorrect"


def test_infer_retrieval_grade_ambiguous_only_blocked_pending() -> None:
    # Цикл t1↔t2: обе pending, обе заблокированы, eligible пуст — не incorrect
    t1b = Task(
        task_id="t1",
        kind="fact_search",
        goal="g1",
        search_queries=["q1"],
        depends_on=["t2"],
        expected_evidence_type="summary_ok",
        done_when="d",
        status="pending",
    )
    t2 = Task(
        task_id="t2",
        kind="fact_search",
        goal="g2",
        search_queries=["q2"],
        depends_on=["t1"],
        expected_evidence_type="summary_ok",
        done_when="d",
        status="pending",
    )
    state = ResearchState(user_query="q", plan=Plan(tasks=[t1b, t2]), retrieval_cache={})
    assert infer_retrieval_grade(state) == "ambiguous"
