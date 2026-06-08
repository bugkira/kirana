# tests/rag/test_user_request_cleaning.py

from unittest.mock import AsyncMock, MagicMock

import pytest

from kirana.rag.schemas import CleanedUserRequest
from kirana.rag.user_request_cleaning import (
    _fallback_cleaned_request,
    _messages_to_block,
    clean_request_text,
    extract_cleaned_request,
    run_request_cleaning,
)

# --- clean_request_text ---


def test_clean_request_text_removes_zws() -> None:
    """Удаление Zero-Width символов."""
    text = "Привет\u200b мир\u200c и\u200d тест\ufeff"
    assert "\u200b" not in clean_request_text(text)
    assert "\u200c" not in clean_request_text(text)
    assert clean_request_text(text) == "Привет мир и тест"


def test_clean_request_text_collapses_newlines() -> None:
    """Схлопывание 3+ переносов в 2."""
    text = "А\n\n\n\nБ"
    assert clean_request_text(text, max_consecutive_newlines=2) == "А\n\nБ"
    text2 = "X\n\n\nY"
    assert clean_request_text(text2, max_consecutive_newlines=2) == "X\n\nY"


def test_clean_request_text_strip() -> None:
    """Trim по краям."""
    assert clean_request_text("  вопрос  ") == "вопрос"
    assert clean_request_text("\n\t текст \n") == "текст"


def test_clean_request_text_preserves_inner_spaces() -> None:
    """Внутренние пробелы и табы не трогаем."""
    text = "один   два\t\tтри"
    assert clean_request_text(text) == "один   два\t\tтри"


def test_clean_request_text_empty() -> None:
    """Пустая строка и только пробелы."""
    assert clean_request_text("") == ""
    assert clean_request_text("   \n\n  ") == ""


# --- _messages_to_block ---


def test_messages_to_block_formats() -> None:
    """Формат role: content."""
    messages = [
        {"role": "user", "content": "Вопрос?"},
        {"role": "assistant", "content": "Ответ."},
    ]
    block = _messages_to_block(messages)
    assert "user: Вопрос?" in block
    assert "assistant: Ответ." in block


def test_messages_to_block_skips_empty_content() -> None:
    """Сообщения с пустым content не попадают в блок."""
    messages = [{"role": "user", "content": ""}, {"role": "user", "content": "Есть"}]
    block = _messages_to_block(messages)
    assert "Есть" in block
    assert block.count("user:") == 1


# --- _fallback_cleaned_request ---


def test_fallback_cleaned_request() -> None:
    """Fallback возвращает is_chitchat=False и questions=[raw]."""
    messages = [{"role": "user", "content": "сырой текст"}]
    out = _fallback_cleaned_request(messages)
    assert out.is_chitchat is False
    assert out.user_facts is None
    assert out.questions == ["сырой текст"]
    assert out.standalone_raw_text == "сырой текст"


# --- extract_cleaned_request (с моком LLM) ---


@pytest.mark.asyncio()
async def test_extract_cleaned_request_empty_messages() -> None:
    """Пустой список сообщений → пустой CleanedUserRequest."""
    out = await extract_cleaned_request([], MagicMock(), dialog_window=6)
    assert out.is_chitchat is False
    assert out.questions == []
    assert out.standalone_raw_text == ""


@pytest.mark.asyncio()
async def test_extract_cleaned_request_with_structured_llm() -> None:
    """Мок with_structured_output возвращает CleanedUserRequest."""
    cleaned = CleanedUserRequest(
        is_chitchat=False,
        user_facts="Пользователь спрашивает про Redis.",
        questions=["Какой дефолтный TTL у Redis?"],
        standalone_raw_text="Пользователь спрашивает про Redis. Какой дефолтный TTL у Redis?",
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=cleaned)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)
    messages = [{"role": "user", "content": "Какой дефолтный TTL у него?"}]
    result = await extract_cleaned_request(messages, mock_llm, dialog_window=6)
    assert result.is_chitchat is False
    assert result.questions == ["Какой дефолтный TTL у Redis?"]
    assert result.standalone_raw_text == cleaned.standalone_raw_text


@pytest.mark.asyncio()
async def test_extract_cleaned_request_chitchat() -> None:
    """Мок возвращает is_chitchat=True."""
    cleaned = CleanedUserRequest(
        is_chitchat=True,
        user_facts=None,
        questions=[],
        standalone_raw_text="Спасибо!",
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=cleaned)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)
    messages = [{"role": "user", "content": "Спасибо"}]
    result = await extract_cleaned_request(messages, mock_llm, dialog_window=6)
    assert result.is_chitchat is True
    assert result.questions == []


@pytest.mark.asyncio()
async def test_extract_cleaned_request_fallback_on_exception() -> None:
    """При исключении из LLM — fallback."""
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(side_effect=RuntimeError("API error"))
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)
    messages = [{"role": "user", "content": "сырой запрос"}]
    result = await extract_cleaned_request(messages, mock_llm, dialog_window=6)
    assert result.is_chitchat is False
    assert result.questions == ["сырой запрос"]
    assert result.standalone_raw_text == "сырой запрос"


# --- run_request_cleaning ---


@pytest.mark.asyncio()
async def test_run_request_cleaning_query_only() -> None:
    """Только query: гигиена + один user message в экстрактор."""
    cleaned = CleanedUserRequest(
        is_chitchat=False,
        user_facts=None,
        questions=["Что такое Redis?"],
        standalone_raw_text="Что такое Redis?",
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=cleaned)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)
    config = MagicMock()
    config.rag_cleaning_dialog_window = 6
    config.rag_cleaning_max_consecutive_newlines = 2
    result = await run_request_cleaning(
        query="  Что такое Redis?\n\n  ", messages=None, llm=mock_llm, config=config
    )
    assert result.standalone_raw_text == "Что такое Redis?"
    assert result.questions == ["Что такое Redis?"]


@pytest.mark.asyncio()
async def test_run_request_cleaning_messages() -> None:
    """messages: гигиена каждого content, обрезка по dialog_window."""
    cleaned = CleanedUserRequest(
        is_chitchat=False,
        user_facts="Пользователь говорит про кэш.",
        questions=["Какой TTL у кэша?"],
        standalone_raw_text="Пользователь говорит про кэш. Какой TTL у кэша?",
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=cleaned)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)
    config = MagicMock()
    config.rag_cleaning_dialog_window = 6
    config.rag_cleaning_max_consecutive_newlines = 2
    messages = [
        {"role": "user", "content": "Как настроить кэш?"},
        {"role": "assistant", "content": "Ответ про кэш."},
        {"role": "user", "content": "  А какой TTL у него?  "},
    ]
    result = await run_request_cleaning(query=None, messages=messages, llm=mock_llm, config=config)
    assert result.questions == ["Какой TTL у кэша?"]
