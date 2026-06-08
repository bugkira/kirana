from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LightRAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    filters: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class LightRAGSource(BaseModel):
    id: str | None = None
    score: float | None = None
    text: str | None = None
    metadata: dict[str, Any] | None = None


class LightRAGQueryResponse(BaseModel):
    answer: str = ""
    sources: list[LightRAGSource] = Field(default_factory=list)

