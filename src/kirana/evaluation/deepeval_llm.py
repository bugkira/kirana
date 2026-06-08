"""Обёртка LLM для DeepEval (OpenAI-compatible)."""

from __future__ import annotations

import asyncio
import os
import random
import time

from deepeval.models.base_model import DeepEvalBaseLLM
from openai import APIStatusError, AsyncOpenAI, OpenAI, RateLimitError
from openai import Timeout as OpenAITimeout


class KiranaJudgeLLM(DeepEvalBaseLLM):
    """Судья для метрик DeepEval (тот же контракт, что PositiveLLM в assist3)."""

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model_name = model_name
        bu = base_url or os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        key = api_key if api_key is not None else os.environ.get("LLM_API_KEY") or os.environ.get(
            "OPENAI_API_KEY",
        )
        timeout_seconds = float(os.environ.get("LLM_TIMEOUT", "300.0"))
        timeout = OpenAITimeout(timeout_seconds, connect=10.0)
        self.client = OpenAI(base_url=bu, api_key=key, timeout=timeout)
        self.async_client = AsyncOpenAI(base_url=bu, api_key=key, timeout=timeout)

    def load_model(self) -> OpenAI:
        return self.client

    def get_model_name(self) -> str:
        return self.model_name

    def _retry_cfg(self) -> tuple[int, float, float]:
        return (
            int(os.environ.get("LLM_MAX_RETRIES", "6")),
            float(os.environ.get("LLM_RETRY_BASE_DELAY", "1.0")),
            float(os.environ.get("LLM_RETRY_MAX_DELAY", "60.0")),
        )

    def _should_retry(self, exc: Exception) -> bool:
        if isinstance(exc, RateLimitError):
            return True
        return isinstance(exc, APIStatusError) and getattr(exc, "status_code", None) == 429

    def _backoff(self, attempt: int, base_delay: float, max_delay: float) -> float:
        delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
        return delay + random.uniform(0.0, min(1.0, delay * 0.1))

    def generate(self, prompt: str) -> str:
        max_retries, base_delay, max_delay = self._retry_cfg()
        last: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                )
                c = response.choices[0].message.content
                return c if isinstance(c, str) else ""
            except Exception as e:
                last = e
                if not self._should_retry(e) or attempt == max_retries:
                    raise
                time.sleep(self._backoff(attempt, base_delay, max_delay))
        if last:
            raise last
        return ""

    async def a_generate(self, prompt: str) -> str:
        max_retries, base_delay, max_delay = self._retry_cfg()
        last: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                response = await self.async_client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                )
                c = response.choices[0].message.content
                return c if isinstance(c, str) else ""
            except Exception as e:
                last = e
                if not self._should_retry(e) or attempt == max_retries:
                    raise
                await asyncio.sleep(self._backoff(attempt, base_delay, max_delay))
        if last:
            raise last
        return ""
