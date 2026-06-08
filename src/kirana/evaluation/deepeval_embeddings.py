"""Эмбеддинги для DeepEval (LangChain OpenAI-совместимый сервер)."""

from __future__ import annotations

import os

from deepeval.models.base_model import DeepEvalBaseEmbeddingModel
from langchain_openai import OpenAIEmbeddings


class KiranaJudgeEmbeddings(DeepEvalBaseEmbeddingModel):
    """Эмбеддинги для Answer Relevancy и др. (как PositiveEmbeddings в assist3)."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.environ.get(
            "EVAL_EMBEDDINGS_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        self.client = OpenAIEmbeddings(
            model=self.model_name,
            openai_api_base=os.environ.get("EMBEDDINGS_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            openai_api_key=os.environ.get("EMBEDDINGS_API_KEY")
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY"),
        )

    def load_model(self) -> OpenAIEmbeddings:
        return self.client

    def embed_text(self, text: str) -> list[float]:
        return list(self.client.embed_query(text))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [list(x) for x in self.client.embed_documents(texts)]

    async def a_embed_text(self, text: str) -> list[float]:
        return list(await self.client.aembed_query(text))

    async def a_embed_texts(self, texts: list[str]) -> list[list[float]]:
        raw = await self.client.aembed_documents(texts)
        return [list(x) for x in raw]

    def get_model_name(self) -> str:
        return self.model_name
