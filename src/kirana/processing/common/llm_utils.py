# src/kirana/processing/common/llm_utils.py
"""Утилиты для работы с LLM."""

import logging
import time
from typing import Any, TypeAlias

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from kirana.core.metrics import inc_llm_request

LLM: TypeAlias = BaseLanguageModel[Any]

logger = logging.getLogger(__name__)


def _get_content(result: Any) -> str:
    """Извлекает текст из ответа LLM (content или str)."""
    content = getattr(result, "content", None)
    return str(content) if content is not None else str(result)


def _is_chat_style_llm(llm: LLM) -> bool:
    """LLM ожидает список сообщений (HumanMessage), а не сырую строку."""
    return hasattr(llm, "model_name") or hasattr(llm, "model")


async def _call_llm_async(llm: LLM, prompt: str) -> str:
    """Вызов LLM через ainvoke или apredict.

    Возвращает сырой результат (строка или объект с content).
    """
    if _is_chat_style_llm(llm):
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        return _get_content(result)
    raw = await llm.ainvoke(prompt)
    return str(raw) if not isinstance(raw, str) else raw


def _call_llm_sync(llm: LLM, prompt: str) -> str:
    """Синхронный вызов LLM через invoke."""
    if _is_chat_style_llm(llm):
        result = llm.invoke([HumanMessage(content=prompt)])
        return _get_content(result)
    raw = llm.invoke(prompt)
    return str(raw) if not isinstance(raw, str) else raw


async def invoke_llm(llm: LLM, prompt: str, *, stage: str = "llm.invoke") -> str:
    """Универсальная функция для вызова LLM с поддержкой разных типов моделей.

    Args:
        llm: Языковая модель (BaseLanguageModel)
        prompt: Текст промпта

    Returns:
        Текст ответа от LLM
    """
    prompt_chars = len(prompt)
    logger.info("LLM invoke_llm start stage=%s prompt_chars=%s", stage, prompt_chars)
    t0 = time.monotonic()
    inc_llm_request(stage=stage, kind="text", status="attempt", llm=llm)
    if hasattr(llm, "ainvoke"):
        try:
            raw = await _call_llm_async(llm, prompt)
            inc_llm_request(stage=stage, kind="text", status="ok", llm=llm)
        except Exception:
            inc_llm_request(stage=stage, kind="text", status="error", llm=llm)
            logger.exception(
                "LLM invoke_llm failed stage=%s prompt_chars=%s elapsed_s=%.2f",
                stage,
                prompt_chars,
                time.monotonic() - t0,
            )
            raise
    elif hasattr(llm, "apredict"):
        try:
            raw = await llm.apredict(prompt)
            raw = str(raw) if not isinstance(raw, str) else raw
            inc_llm_request(stage=stage, kind="text", status="ok", llm=llm)
        except Exception:
            inc_llm_request(stage=stage, kind="text", status="error", llm=llm)
            logger.exception(
                "LLM invoke_llm failed stage=%s prompt_chars=%s elapsed_s=%.2f",
                stage,
                prompt_chars,
                time.monotonic() - t0,
            )
            raise
    else:
        try:
            raw = _call_llm_sync(llm, prompt)
            inc_llm_request(stage=stage, kind="text", status="ok", llm=llm)
        except Exception:
            inc_llm_request(stage=stage, kind="text", status="error", llm=llm)
            logger.exception(
                "LLM invoke_llm failed stage=%s prompt_chars=%s elapsed_s=%.2f",
                stage,
                prompt_chars,
                time.monotonic() - t0,
            )
            raise
    elapsed = time.monotonic() - t0
    out = raw.strip()
    logger.info(
        "LLM invoke_llm done stage=%s prompt_chars=%s response_chars=%s elapsed_s=%.2f",
        stage,
        prompt_chars,
        len(out),
        elapsed,
    )
    return out
