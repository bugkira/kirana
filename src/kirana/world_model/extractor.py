# src/kirana/world_model/extractor.py
"""WorldModelExtractor: LLM + structured output — скан одного чанка по семи доменам онтологии."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import TYPE_CHECKING, Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
from openai import RateLimitError
from pydantic import BaseModel

from kirana.config import settings
from kirana.core.metrics import inc_llm_request
from kirana.fandom_wiki.llm.factory import create_fandom_wiki_llm
from kirana.world_model.prompts import WORLD_ONTOLOGY_CHUNK_SYSTEM, build_chunk_scan_human
from kirana.world_model.schemas import ChunkOntologyScanResponse

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _raise_unexpected_structured_type(out: object) -> None:
    msg = f"Unexpected structured output type: {type(out)}"
    raise TypeError(msg)


async def _sleep_after_rate_limit(exc: RateLimitError, attempt: int) -> None:
    retry_after_sec: float | None = None
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            h = resp.headers.get("retry-after")
            if h is not None:
                retry_after_sec = float(h)
        except (TypeError, ValueError):
            retry_after_sec = None
    if retry_after_sec is not None and retry_after_sec > 0:
        base = min(120.0, retry_after_sec)
    else:
        base = min(120.0, 5.0 * (2**attempt))
    delay = base + random.uniform(0.0, 2.0)  # noqa: S311
    logger.info("world_model: sleeping %.1fs after RateLimitError (attempt=%s)", delay, attempt + 1)
    await asyncio.sleep(delay)


async def _invoke_structured_world_model(
    llm: BaseLanguageModel[Any],
    schema: type[T],
    *,
    system: str,
    human: str,
    context: str,
) -> T:
    if not hasattr(llm, "with_structured_output"):
        msg = "LLM does not support with_structured_output"
        raise RuntimeError(msg)
    structured = llm.with_structured_output(schema)
    last_exc: BaseException | None = None
    attempts = 1 + max(0, settings.fandom_wiki_llm_retries)
    for attempt in range(attempts):
        stage = f"world_model.{context}"
        try:
            inc_llm_request(stage=stage, kind="structured", status="attempt", llm=llm)
            out = await structured.ainvoke(
                [SystemMessage(content=system), HumanMessage(content=human)],
            )
            inc_llm_request(stage=stage, kind="structured", status="ok", llm=llm)
            if isinstance(out, schema):
                return out
            if isinstance(out, dict):
                return schema.model_validate(out)
            _raise_unexpected_structured_type(out)
        except (TimeoutError, TypeError, ValueError) as e:
            inc_llm_request(stage=stage, kind="structured", status="error", llm=llm)
            last_exc = e
            logger.warning(
                "world_model LLM attempt %s/%s failed (%s): %s",
                attempt + 1,
                attempts,
                context,
                e,
            )
            if attempt + 1 < attempts:
                await asyncio.sleep(1.5 * (attempt + 1))
        except RateLimitError as e:
            inc_llm_request(stage=stage, kind="structured", status="error", llm=llm)
            last_exc = e
            logger.warning(
                "world_model LLM rate limited attempt %s/%s (%s): %s",
                attempt + 1,
                attempts,
                context,
                e,
            )
            if attempt + 1 < attempts:
                await _sleep_after_rate_limit(e, attempt)
    assert last_exc is not None
    raise last_exc


async def invoke_structured_world_model(
    llm: BaseLanguageModel[Any],
    response_model: type[T],
    *,
    system: str,
    human: str,
    stage_context: str,
) -> T:
    """Публичная обёртка для structured output (синтез механики по куче и др.)."""
    return await _invoke_structured_world_model(
        llm,
        response_model,
        system=system,
        human=human,
        context=stage_context,
    )


class WorldModelExtractor:
    """Сканирует чанк: для каждого из семи доменов — есть ли релевантная информация."""

    def __init__(self, llm: BaseLanguageModel[Any] | None = None) -> None:
        self._llm = llm

    def _resolve_llm(self) -> BaseLanguageModel[Any]:
        if self._llm is not None:
            return self._llm
        llm = create_fandom_wiki_llm(phase="a")
        if llm is None:
            msg = "WorldModelExtractor: LLM не сконфигурирован (create_fandom_wiki_llm вернул None)"
            raise RuntimeError(msg)
        return llm

    async def scan_chunk(
        self,
        chunk_text: str,
        *,
        chunk_id: str | None = None,
    ) -> ChunkOntologyScanResponse:
        """Один structured-вызов на чанк."""
        llm = self._resolve_llm()
        human = build_chunk_scan_human(chunk_text=chunk_text, chunk_id=chunk_id)
        return await _invoke_structured_world_model(
            llm,
            ChunkOntologyScanResponse,
            system=WORLD_ONTOLOGY_CHUNK_SYSTEM,
            human=human,
            context="chunk_ontology_scan",
        )
