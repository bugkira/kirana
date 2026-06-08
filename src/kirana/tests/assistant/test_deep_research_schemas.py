from uuid import uuid4


def test_deep_research_schemas_minimal_happy_path() -> None:
    from kirana.assistant.deep_research.schemas import (
        AspectItem,
        AspectPlan,
        BaselineDigest,
        DeepResearchModeOptions,
        DeepResearchValueReport,
        EvidenceItem,
        PatternHit,
        Plan,
        CorpusCluster,
        ResearchControllerDecision,
        ResearchState,
        ResearchNotebookEntry,
        SearchTrajectoryItem,
        SupportItem,
        Task,
        VerificationReport,
    )

    options = DeepResearchModeOptions(
        max_iterations=3,
        deadline_sec=10,
        max_parallel_searches=2,
        max_plan_tasks_total=5,
        max_total_candidates=10,
    )
    task = Task(
        task_id="task_1",
        kind="fact_search",
        goal="Найти факт",
        search_queries=["Кто герой?"],
        aspect_ids=["answer"],
        priority=0,
        expected_evidence_type="summary_ok",
        done_when="Есть фрагмент",
    )
    plan = Plan(schema_version="v1", tasks=[task])
    cid = uuid4()
    evidence = EvidenceItem(
        task_id="task_1",
        claim_id="c1",
        claim="Найден факт.",
        confidence=0.5,
        supports=[SupportItem(chunk_id=cid, exact_quote=None, relevance_note="Подтверждает")],
        aspect_ids=["answer"],
    )
    verification = VerificationReport(
        iteration=0,
        coverage={},
        evidence_sufficiency=True,
        retrieval_grade="ambiguous",
        contradictions=[],
        next_action="synthesize",
        replan_suggestions=[],
        final_context_chunk_ids=[cid],
    )
    state = ResearchState(
        user_query="Q",
        options=options,
        plan=plan,
        baseline_digest=BaselineDigest(query="Q", chunk_ids=[cid], retrieved_count=1),
        aspect_plan=AspectPlan(aspects=[AspectItem(aspect_id="answer", question="Найти факт")]),
        scratchpad=[evidence],
        verification=verification,
        search_trajectory=[
            SearchTrajectoryItem(iteration=0, task_id="task_1", aspect_ids=["answer"], query="Q", candidates_count=1),
        ],
        value_report=DeepResearchValueReport(
            baseline_chunk_ids=[cid],
            final_chunk_ids=[cid],
            covered_aspect_ids=["answer"],
            new_claims_count=1,
        ),
        pattern_hits=[PatternHit(pattern="Q", chunk_id=cid)],
        corpus_clusters=[
            CorpusCluster(cluster_id="cluster_1", patterns=["Q"], hit_chunk_ids=[cid], window_chunk_ids=[cid]),
        ],
        research_notebook=[
            ResearchNotebookEntry(entry_id="cluster_1", title="Pattern cluster", patterns=["Q"], chunk_ids=[cid]),
        ],
        research_decisions=[
            ResearchControllerDecision(
                round_index=0,
                understanding="Понятен основной факт.",
                is_sufficient=True,
                stop_reason="covered",
            ),
        ],
    )
    assert state.user_query == "Q"
    assert state.plan is not None
    assert state.plan.tasks[0].aspect_ids == ["answer"]
    assert state.aspect_plan is not None
    assert state.research_notebook[0].source_role == "pattern_cluster"
    assert state.research_decisions[0].is_sufficient


def test_task_coerces_missing_goal_from_done_when() -> None:
    from kirana.assistant.deep_research.schemas import Plan, Task

    raw = {
        "schema_version": "v1",
        "tasks": [
            {
                "task_id": "T1",
                "kind": "fact_search",
                "search_queries": ["test query"],
                "expected_evidence_type": "summary_ok",
                "done_when": "Найден отрывок в тексте",
            },
        ],
    }
    plan = Plan.model_validate(raw)
    assert len(plan.tasks) == 1
    t = plan.tasks[0]
    assert t.goal == "Найден отрывок в тексте"
    assert isinstance(t, Task)


def test_task_coerces_missing_goal_from_first_search_query() -> None:
    from kirana.assistant.deep_research.schemas import Plan

    raw = {
        "schema_version": "v1",
        "tasks": [
            {
                "id": 1,
                "kind": "broad_exploration",
                "search_queries": ["  фамилия героя  "],
                "expected_evidence_type": "quote_required",
                # Пробелы дают непустой done_when для схемы, но goal не берём из strip-пустой строки.
                "done_when": " \t ",
            },
        ],
    }
    plan = Plan.model_validate(raw)
    assert plan.tasks[0].goal == "фамилия героя"
    assert plan.tasks[0].task_id == "1"

