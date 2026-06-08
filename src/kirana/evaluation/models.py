"""Pydantic-модели для LLM-отбора и генерации синтетических QA."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ChunkSuitability(BaseModel):
    """Оценка пригодности фрагмента для RAG-вопроса перед генерацией QA."""

    is_suitable: bool = Field(
        ...,
        description="Можно ли делать из этого окна реалистичный пользовательский вопрос",
    )
    reason: str = Field(..., description="Короткое объяснение решения")
    user_intent: str = Field(
        ...,
        min_length=5,
        description="Реалистичная цель читателя/пользователя вне текста",
    )
    expected_question_family: str = Field(
        ...,
        min_length=3,
        description="Факт | лор | сюжет | персонаж | причина/следствие | краткое объяснение",
    )
    semantic_facts: list[str] = Field(
        ...,
        description="Смысловые факты, которые стоит проверять в ответе",
        max_length=8,
    )
    entities: list[str] = Field(
        ...,
        description="Имена, предметы, места и термины из фрагмента",
        max_length=10,
    )
    quality_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Оценка пригодности окна: 0.0-1.0",
    )


class QAQualityVerdict(BaseModel):
    """LLM-as-a-judge оценка уже сгенерированной QA-пары."""

    is_acceptable: bool = Field(..., description="Можно ли записывать кейс в golden")
    score: float = Field(..., ge=0.0, le=1.0, description="Итоговая оценка качества QA")
    reject_reason: str = Field(default="", description="Причина отказа, если кейс плохой")
    has_realistic_user_intent: bool = Field(..., description="Похож ли вопрос на запрос читателя")
    avoids_narrator_pov: bool = Field(..., description="Нет ли в вопросе POV рассказчика от первого лица")
    not_trivia_wording: bool = Field(..., description="Не викторина по дословной метафоре/мелочи")
    not_context_order_dependent: bool = Field(..., description="Нет ли зависимости от 'выше/ранее в тексте'")
    single_focus: bool = Field(..., description="Один вопрос, без склейки несвязанных задач")


class QAPair(BaseModel):
    """Одна пара вопрос–ответ по **одному** фрагменту художественного текста."""

    question: str = Field(..., description="Вопрос читателя к тексту")
    answer: str = Field(
        ...,
        description="Краткий эталонный ответ, опирающийся только на переданный фрагмент",
    )
    difficulty: str = Field(
        ...,
        description="простой | средний | сложный",
    )
    question_type: str = Field(
        ...,
        description=(
            "точечный_факт | мотивация_персонажа | перефраз_и_смысл | "
            "сравнение_в_тексте | отрицательный_или_шумной_контекст"
        ),
    )
    ground_truth_contexts: list[str] = Field(
        ...,
        description="1–3 коротких фрагмента-обоснования из целевого чанка; не hard criterion для retrieval",
        min_length=1,
        max_length=4,
    )
    retrieval_anchors: list[str] = Field(
        ...,
        description=(
            "4–8 смысловых опор: имена, предметы, устойчивые фразы 2–6 слов, "
            "как формулировал бы читатель вне книги"
        ),
        min_length=4,
        max_length=10,
    )

    @field_validator("difficulty", mode="before")
    @classmethod
    def normalize_difficulty(cls, v: object) -> object:
        if not isinstance(v, str):
            return v
        key = v.strip().lower()
        return {"simple": "простой", "easy": "простой", "medium": "средний", "hard": "сложный"}.get(
            key,
            v,
        )
