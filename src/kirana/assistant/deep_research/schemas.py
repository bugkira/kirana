from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID  # noqa: TCH003

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

DeepResearchSynthesisKind = Literal["rag_answer", "mechanics_fundamentals", "geography_fundamentals"]

DeepResearchTaskStatus = Literal["pending", "running", "completed", "failed", "skipped"]
DeepResearchStateStatus = Literal["running", "partial", "completed", "failed"]
TaskKind = Literal["fact_search", "broad_exploration"]
ExpectedEvidenceType = Literal["quote_required", "summary_ok"]
NextAction = Literal["replan", "synthesize", "stop_partial"]
RetrievalKind = Literal["dense", "sparse", "hybrid"]
RetrievalGrade = Literal["correct", "ambiguous", "incorrect"]
AspectImportance = Literal["high", "medium", "low"]
AspectStatus = Literal["missing", "partial", "covered"]
EvidenceSourceRole = Literal["pattern_cluster", "rag_baseline", "semantic_followup", "unknown"]


class DeepResearchModeOptions(BaseModel):
    max_iterations: int = Field(default=4, ge=1, le=50)
    # По умолчанию deep research может занимать минуты (planner + retrieval + reader + synthesis).
    deadline_sec: int | None = Field(default=240, ge=1, le=60 * 30)
    planner_timeout_sec: int | None = Field(
        default=180,
        ge=1,
        le=60 * 30,
        description="Таймаут планировщика (LLM). None = без отдельного таймаута (только общий deadline).",
    )
    reader_timeout_sec_per_task: int | None = Field(
        default=120,
        ge=1,
        le=60 * 30,
        description="Таймаут reader (LLM) на одну задачу. None = без отдельного таймаута (только общий deadline).",
    )
    verifier_timeout_sec: int | None = Field(
        default=60,
        ge=1,
        le=60 * 30,
        description="Таймаут верификатора (LLM). None = без отдельного таймаута (только общий deadline).",
    )
    reader_top_chunks_per_task: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Сколько top чанков из retrieval_cache отдавать reader'у на одну задачу.",
    )
    max_parallel_searches: int = Field(default=6, ge=1, le=32)
    max_plan_tasks_total: int = Field(default=12, ge=1, le=200)
    max_total_candidates: int = Field(default=80, ge=1, le=1000)
    max_query_variants_per_task: int = Field(
        default=6,
        ge=1,
        le=50,
        description="Ограничение на число query-вариантов (fan-out/HyDE) для одной search_query в deep research.",
    )
    synthesis: DeepResearchSynthesisKind = Field(
        default="rag_answer",
        description=(
            "Итоговый синтез: rag_answer — обычный ответ RAG+refine; "
            "mechanics_fundamentals — structured MechanicsFundamentalsV0 по чанкам final_context_chunk_ids; "
            "geography_fundamentals — structured GeographyFundamentalsV0 по тем же чанкам."
        ),
    )


_TASK_GOAL_FALLBACK_MAX_LEN = 2000


class Task(BaseModel):
    task_id: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("task_id", "id"),
        description="Уникальный id задачи (поддерживает legacy ключ 'id' из планировщика).",
    )
    kind: TaskKind
    goal: str = Field(..., min_length=1)
    search_queries: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    aspect_ids: list[str] = Field(
        default_factory=list,
        description="Смысловые аспекты вопроса, для которых выполняется задача поиска.",
    )
    priority: int = Field(default=0, ge=0, le=1000)
    expected_evidence_type: ExpectedEvidenceType
    done_when: str = Field(..., min_length=1)
    status: DeepResearchTaskStatus = "pending"

    @model_validator(mode="before")
    @classmethod
    def coerce_goal_when_missing(cls, data: Any) -> Any:
        """LLM часто заполняет только done_when и search_queries; без goal план не проходит validate.

        Восстанавливаем goal из done_when или первой search_query, чтобы JSON контракт оставался строгим,
        а парсинг не уходил в fallback structured_output с другим планом.
        """
        if not isinstance(data, dict):
            return data
        raw_goal = data.get("goal")
        if isinstance(raw_goal, str) and raw_goal.strip():
            return data
        goal_text: str | None = None
        done_when = data.get("done_when")
        if isinstance(done_when, str) and done_when.strip():
            goal_text = done_when.strip()[:_TASK_GOAL_FALLBACK_MAX_LEN]
        if goal_text is None:
            queries = data.get("search_queries")
            if isinstance(queries, list):
                for q in queries:
                    if isinstance(q, str) and q.strip():
                        goal_text = q.strip()[:_TASK_GOAL_FALLBACK_MAX_LEN]
                        break
        if goal_text is None:
            return data
        return {**data, "goal": goal_text}

    @field_validator("task_id", mode="before")
    @classmethod
    def coerce_task_id_to_str(cls, v: Any) -> str:
        # Planner sometimes returns numeric ids (legacy `id: 1`); keep them stable as strings.
        return str(v) if v is not None else ""


class Plan(BaseModel):
    schema_version: str = Field(default="v1")
    tasks: list[Task] = Field(default_factory=list)
    plan_notes: str | None = None


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    doc_id: UUID | None = None
    score: float | None = None
    rank_features: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    task_id: str
    query: str
    query_variant: str | None = None
    retrieval_kind: RetrievalKind = "hybrid"
    candidates: list[RetrievedChunk] = Field(default_factory=list)


class BaselineDigest(BaseModel):
    query: str = Field(..., min_length=1)
    chunk_ids: list[UUID] = Field(default_factory=list)
    retrieved_count: int = Field(default=0, ge=0)
    status: str = "retrieval_only"
    latency_ms: int | None = Field(default=None, ge=0)
    notes: str | None = None


class AspectItem(BaseModel):
    aspect_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    search_hints: list[str] = Field(default_factory=list)
    status: AspectStatus = "missing"
    importance: AspectImportance = "medium"


class AspectPlan(BaseModel):
    schema_version: str = "v1"
    aspects: list[AspectItem] = Field(default_factory=list)
    notes: str | None = None


class SearchTrajectoryItem(BaseModel):
    iteration: int = Field(..., ge=0)
    task_id: str = Field(..., min_length=1)
    aspect_ids: list[str] = Field(default_factory=list)
    query: str = Field(..., min_length=1)
    candidates_count: int = Field(default=0, ge=0)
    elapsed_ms: int | None = Field(default=None, ge=0)
    produced_new_evidence: bool | None = None


class DeepResearchValueReport(BaseModel):
    baseline_chunk_ids: list[UUID] = Field(default_factory=list)
    final_chunk_ids: list[UUID] = Field(default_factory=list)
    covered_aspect_ids: list[str] = Field(default_factory=list)
    missing_aspect_ids: list[str] = Field(default_factory=list)
    new_claims_count: int = Field(default=0, ge=0)
    lost_baseline_chunk_ids: list[UUID] = Field(default_factory=list)
    no_added_value: bool = False
    notes: str | None = None


class PatternHit(BaseModel):
    pattern: str = Field(..., min_length=1)
    chunk_id: UUID
    score: float | None = None
    matched_field: str | None = None
    preview: str | None = None
    unit_id: UUID | None = None
    sequence_order_in_unit: int | None = None
    source_id: UUID | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CorpusCluster(BaseModel):
    cluster_id: str = Field(..., min_length=1)
    patterns: list[str] = Field(default_factory=list)
    hit_chunk_ids: list[UUID] = Field(default_factory=list)
    window_chunk_ids: list[UUID] = Field(default_factory=list)
    unit_id: UUID | None = None
    sequence_start: int | None = None
    sequence_end: int | None = None
    hits_count: int = Field(default=0, ge=0)
    read: bool = False
    summary: str | None = None


class ResearchNotebookEntry(BaseModel):
    entry_id: str = Field(..., min_length=1)
    source_role: EvidenceSourceRole = "pattern_cluster"
    title: str
    patterns: list[str] = Field(default_factory=list)
    chunk_ids: list[UUID] = Field(default_factory=list)
    text_excerpt: str | None = None
    notes: list[str] = Field(default_factory=list)


class ResearchControllerDecision(BaseModel):
    round_index: int = Field(..., ge=0)
    understanding: str = ""
    known_facts: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    next_patterns: list[str] = Field(default_factory=list)
    read_cluster_ids: list[str] = Field(default_factory=list)
    is_sufficient: bool = False
    stop_reason: str | None = None


class SupportItem(BaseModel):
    chunk_id: UUID
    exact_quote: str | None = None
    relevance_note: str = Field(..., min_length=1)


class EvidenceItem(BaseModel):
    task_id: str
    claim_id: str
    claim: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    supports: list[SupportItem] = Field(default_factory=list)
    aspect_ids: list[str] = Field(default_factory=list)
    source_role: EvidenceSourceRole = "unknown"


class ReplanSuggestion(BaseModel):
    reason: str = Field(..., min_length=1)
    suggested_kind: TaskKind = "fact_search"
    suggested_query: str | None = None
    expected_evidence_type: ExpectedEvidenceType = "summary_ok"
    aspect_ids: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    iteration: int = Field(..., ge=0, le=10_000)
    coverage: dict[str, Any] = Field(default_factory=dict)
    evidence_sufficiency: bool = False
    retrieval_grade: RetrievalGrade = "ambiguous"
    contradictions: list[dict[str, Any]] = Field(default_factory=list)
    next_action: NextAction = "replan"
    replan_suggestions: list[ReplanSuggestion] = Field(default_factory=list)
    final_context_chunk_ids: list[UUID] = Field(default_factory=list)
    covered_task_ids: list[str] = Field(
        default_factory=list,
        description="Задачи текущего плана, признанные покрытыми evidence (для отметки status=completed).",
    )


class ResearchState(BaseModel):
    user_query: str = Field(..., min_length=1)
    cleaned_query: str | None = None
    retrieval_filter_hint: str | None = Field(
        default=None,
        description=(
            "Краткая строка для планировщика: какие фильтры сужают retrieval (одна книга/документ). "
            "Смысл для модели: искать только по чанкам текста произведения в индексе, без интернета и внешних баз."
        ),
    )
    options: DeepResearchModeOptions = Field(default_factory=DeepResearchModeOptions)

    plan: Plan | None = None
    baseline_digest: BaselineDigest | None = None
    aspect_plan: AspectPlan | None = None
    retrieval_cache: dict[str, RetrievalResult] = Field(default_factory=dict)  # task_id -> result
    scratchpad: list[EvidenceItem] = Field(default_factory=list)
    verification: VerificationReport | None = None
    search_trajectory: list[SearchTrajectoryItem] = Field(default_factory=list)
    value_report: DeepResearchValueReport | None = None
    pattern_hits: list[PatternHit] = Field(default_factory=list)
    corpus_clusters: list[CorpusCluster] = Field(default_factory=list)
    research_notebook: list[ResearchNotebookEntry] = Field(default_factory=list)
    research_decisions: list[ResearchControllerDecision] = Field(default_factory=list)
    pending_replan_suggestions: list[ReplanSuggestion] = Field(
        default_factory=list,
        description="Подсказки верификатора для append-only добавления задач на следующей итерации.",
    )

    iteration: int = 0
    status: DeepResearchStateStatus = "running"
    final_context_chunk_ids: list[UUID] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)

    # Observability: timings for planner/executor/reader/verifier/synthesis + per-task breakdowns.
    timings_ms: dict[str, Any] = Field(default_factory=dict)
    retrieval_query_timings: list[dict[str, Any]] = Field(default_factory=list)
    reader_task_timings: list[dict[str, Any]] = Field(default_factory=list)

    trace: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),  # noqa: UP017
    )

