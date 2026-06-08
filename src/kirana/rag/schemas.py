# Схемы для RAG постобработки: экстрактор утверждений для NLI.
# architecture/data_processing/DONE_rag_postprocessing/rag_postprocessing_phase3_implementation.md

from pydantic import BaseModel, Field


class NLIClaim(BaseModel):
    """Одно утверждение для проверки NLI (premise из чанков, hypothesis =
    statement)."""

    statement: str = Field(
        ...,
        description="Атомарное логическое утверждение (гипотеза), полностью понятное без контекста (раскрой местоимения). Без квадратных скобок внутри.",
    )
    source_refs: list[int] = Field(
        ...,
        min_length=1,
        description="Номера фрагментов [N], на которые опирается это утверждение.",
    )


class ExtractionResult(BaseModel):
    """Результат вызова модели-экстрактора: список проверяемых утверждений."""

    claims: list[NLIClaim] = Field(
        ...,
        description="Список всех фактов, подлежащих проверке из текста.",
    )


class CleanedUserRequest(BaseModel):
    """Результат user request cleaning: факты, вопросы (standalone), флаг
    chitchat."""

    is_chitchat: bool = Field(
        ...,
        description="True только если очевидно не требуется RAG (спасибо, пока и т.п.).",
    )
    user_facts: str | None = Field(
        None,
        description="Утверждения и факты от пользователя, местоимения заменены на сущности.",
    )
    questions: list[str] = Field(
        default_factory=list,
        description="Список извлечённых вопросов, каждый standalone.",
    )
    standalone_raw_text: str = Field(
        ...,
        description="Объединённый текст (факты + вопросы) для retrieval и последующих модулей.",
    )
