# src/kirana/rag/user_request_cleaning.py
# User request cleaning: детерминированная гигиена + LLM-экстрактор (факты, вопросы, standalone).
# architecture/assistant/DONE_preprocessing/user_request_cleaning/

import logging
import re
import unicodedata
from typing import Any, cast

from langchain_core.messages import HumanMessage, SystemMessage

from kirana.rag.prompts import RAG_CLEANING_EXTRACTOR_SYSTEM
from kirana.rag.schemas import CleanedUserRequest

# Тип для сообщений диалога (role + content)
MessagesList = list[dict[str, Any]]

logger = logging.getLogger(__name__)

# Zero-Width и подобные символы: Cf (format) + явный список
ZWS_CODEPOINTS = frozenset(
    ord(c)
    for c in (
        "\u200b",  # ZWSP
        "\u200c",  # ZWNJ
        "\u200d",  # ZWJ
        "\ufeff",  # BOM
    )
)


def clean_request_text(
    text: str,
    *,
    max_consecutive_newlines: int = 2,
) -> str:
    """Детерминированная гигиена текста запроса: ZWS, схлопывание переносов,
    trim.

    Внутренние пробелы/табы не меняем (сохраняем код, цитаты).
    """
    if not text:
        return ""
    # Удаление Zero-Width и символов категории Cf
    cleaned = "".join(
        c for c in text if ord(c) not in ZWS_CODEPOINTS and unicodedata.category(c) != "Cf"
    )
    # Схлопывание 3+ переносов в max_consecutive_newlines
    if max_consecutive_newlines >= 1:
        replacement = "\n" * max_consecutive_newlines
        cleaned = re.sub(r"\n{3,}", replacement, cleaned)
    return cleaned.strip()


def _messages_to_block(messages: MessagesList) -> str:
    """Форматирует список сообщений в текстовый блок для промпта."""
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def _fallback_cleaned_request(messages: MessagesList) -> CleanedUserRequest:
    """Fallback при ошибке экстрактора: пассивный результат без потери
    текста."""
    user_contents = [
        (m.get("content") or "").strip()
        for m in messages
        if m.get("role") == "user" and (m.get("content") or "").strip()
    ]
    original_text = "\n".join(user_contents) if user_contents else ""
    return CleanedUserRequest(
        is_chitchat=False,
        user_facts=None,
        questions=[original_text] if original_text else [],
        standalone_raw_text=original_text,
    )


async def extract_cleaned_request(
    messages: MessagesList,
    llm: Any,
    *,
    dialog_window: int = 6,
) -> CleanedUserRequest:
    """Вызывает LLM-экстрактор по последним сообщениям; возвращает
    CleanedUserRequest.

    При ошибке или отсутствии with_structured_output — fallback
    (is_chitchat=False, questions=[raw]).
    """
    if not messages:
        return CleanedUserRequest(
            is_chitchat=False,
            user_facts=None,
            questions=[],
            standalone_raw_text="",
        )
    window = messages[-dialog_window:] if len(messages) > dialog_window else messages
    messages_block = _messages_to_block(window)

    use_structured = False
    structured_llm = None
    if hasattr(llm, "with_structured_output"):
        try:
            structured_llm = llm.with_structured_output(CleanedUserRequest)
            use_structured = True
        except (ValueError, AttributeError, TypeError) as e:
            logger.warning(
                "Request cleaning: with_structured_output недоступен: %s",
                e,
            )

    if not use_structured or structured_llm is None:
        return _fallback_cleaned_request(window)

    prompt_content = f"Диалог:\n\n{messages_block}\n\nВыдели факты, вопросы (standalone) и сформируй standalone_raw_text. is_chitchat — только при очевидной вежливой реплике без вопроса."

    try:
        raw_result = await structured_llm.ainvoke(
            [
                SystemMessage(content=RAG_CLEANING_EXTRACTOR_SYSTEM),
                HumanMessage(content=prompt_content),
            ],
        )
        if raw_result is not None and isinstance(raw_result, CleanedUserRequest):
            return cast("CleanedUserRequest", raw_result)
    except (ValueError, TypeError, RuntimeError, OSError) as e:
        logger.warning("Request cleaning: ошибка вызова экстрактора: %s", e)

    return _fallback_cleaned_request(window)


async def run_request_cleaning(
    query: str | None,
    messages: MessagesList | None,
    llm: Any,
    config: Any,
) -> CleanedUserRequest:
    """Единая точка входа: гигиена + экстрактор.

    При только query — один user message.
    """
    max_newlines = getattr(config, "rag_cleaning_max_consecutive_newlines", 2)
    dialog_window = getattr(config, "rag_cleaning_dialog_window", 6)

    if messages is not None:
        cleaned_contents = [
            clean_request_text((m.get("content") or ""), max_consecutive_newlines=max_newlines)
            for m in messages
        ]
        msg_list: MessagesList = [
            {"role": m["role"], "content": cleaned_contents[i]}
            for i, m in enumerate(messages)
            if cleaned_contents[i]
        ]
        if not msg_list:
            return CleanedUserRequest(
                is_chitchat=False,
                user_facts=None,
                questions=[],
                standalone_raw_text="",
            )
        return await extract_cleaned_request(msg_list, llm, dialog_window=dialog_window)

    if query is not None:
        cleaned_query = clean_request_text(query, max_consecutive_newlines=max_newlines)
        if not cleaned_query:
            return CleanedUserRequest(
                is_chitchat=False,
                user_facts=None,
                questions=[],
                standalone_raw_text="",
            )
        single_message = [{"role": "user", "content": cleaned_query}]
        return await extract_cleaned_request(single_message, llm, dialog_window=dialog_window)

    return CleanedUserRequest(
        is_chitchat=False,
        user_facts=None,
        questions=[],
        standalone_raw_text="",
    )
