# tests/rag/test_chain.py

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document
from typing import Any

from kirana.rag.chain import RAGChain, build_chunks_used
from kirana.rag.constants import RAG_NO_ANSWER_EMPTY_CONTEXT, RAG_NO_ANSWER_IN_CONTEXT


@pytest.fixture()
def mock_retriever_empty() -> Any:
    """Retriever, возвращающий пустой список (0 чанков)."""
    retriever = MagicMock()
    retriever.aget_relevant_documents = AsyncMock(return_value=[])
    retriever.get_relevant_documents = MagicMock(return_value=[])
    return retriever


@pytest.fixture()
def mock_retriever_two_docs() -> Any:
    """Retriever с двумя чанками для тестов постобработки."""
    docs = [
        Document(page_content="Фрагмент первый. Текст из источника.", metadata={"source": "doc1"}),
        Document(page_content="Фрагмент второй. Ещё текст.", metadata={"source": "doc2"}),
    ]
    retriever = MagicMock()
    retriever.aget_relevant_documents = AsyncMock(return_value=docs)
    retriever.get_relevant_documents = MagicMock(return_value=docs)
    return retriever


@pytest.fixture()
def mock_llm() -> Any:
    """Мок LLM — не должен вызываться при пустом контексте."""
    llm = MagicMock()
    llm.ainvoke = AsyncMock()
    llm.invoke = MagicMock()
    return llm


@pytest.mark.asyncio()
async def test_ainvoke_empty_context_returns_canonical_phrase_without_calling_llm(
    mock_retriever_empty,
    mock_llm,
) -> None:
    """При 0 чанков ainvoke возвращает каноническую фразу и не вызывает LLM."""
    chain = RAGChain(
        retriever=mock_retriever_empty,
        llm=mock_llm,
        return_source_documents=True,
    )

    result = await chain.ainvoke(query="любой вопрос")

    assert result["result"] == RAG_NO_ANSWER_EMPTY_CONTEXT
    assert result["source_documents"] == []
    assert result["status"] == "context_insufficient"
    mock_llm.ainvoke.assert_not_called()


def test_invoke_empty_context_returns_canonical_phrase_without_calling_llm(
    mock_retriever_empty,
    mock_llm,
) -> None:
    """При 0 чанков invoke (sync) возвращает каноническую фразу и не вызывает LLM.

    invoke() внутри вызывает asyncio.run(); на главном потоке это сбивает session loop
    pytest-asyncio, поэтому выполняем в отдельном потоке.
    """
    chain = RAGChain(
        retriever=mock_retriever_empty,
        llm=mock_llm,
        return_source_documents=True,
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(chain.invoke, query="любой вопрос").result()

    assert result["result"] == RAG_NO_ANSWER_EMPTY_CONTEXT
    assert result["source_documents"] == []
    assert result["status"] == "context_insufficient"
    mock_llm.invoke.assert_not_called()


# --- Интеграция постобработки (validate_answer, chunks_used, validation_report, refine) ---


def _make_postprocess_config(
    validate_citations=True,
    validate_quotes=False,
    validation_report_in_response=True,
    enable_self_refine=False,
    max_refine_attempts=1,
):
    """Конфиг постобработки для тестов."""
    cfg = MagicMock()
    cfg.rag_validate_citations = validate_citations
    cfg.rag_validate_quotes = validate_quotes
    cfg.rag_quote_similarity_threshold = 0.95
    cfg.rag_validation_report_in_response = validation_report_in_response
    cfg.rag_enable_self_refine = enable_self_refine
    cfg.rag_max_refine_attempts = max_refine_attempts
    cfg.rag_validate_consistency = False  # без экстрактора/NLI в этих тестах
    # Чтобы getattr(cfg, ...) не возвращал MagicMock в user_request_cleaning и др.:
    cfg.rag_use_request_cleaning = False
    cfg.rag_cleaning_max_consecutive_newlines = 2
    cfg.rag_cleaning_dialog_window = 6
    cfg.rag_add_neighbor_chunks = False
    cfg.rag_neighbor_chunks_per_side = 1
    cfg.rag_max_context_tokens = 8000
    cfg.rag_use_hierarchical_context = False
    # fan-out retrieval defaults for tests (явно, чтобы getattr не возвращал MagicMock)
    cfg.rag_enable_query_fanout = False
    cfg.rag_num_paraphrases = 0
    cfg.rag_enable_hyde = False
    cfg.rag_hyde_max_sentences = 6
    cfg.rag_fanout_pool_max_candidates = 80
    cfg.rag_fanout_timing_repro = False
    return cfg


@pytest.mark.asyncio()
async def test_ainvoke_with_postprocess_returns_chunks_used_and_validation_report(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При postprocess_config и rag_validation_report_in_response в result есть chunks_used и validation_report."""
    cfg = _make_postprocess_config(validation_report_in_response=True)
    mock_llm.ainvoke.return_value = MagicMock(content="Ответ по контексту [1] и [2].")

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert "result" in result
    assert result["result"] == "Ответ по контексту [1] и [2]."
    assert "chunks_used" in result
    assert len(result["chunks_used"]) == 2
    assert result["chunks_used"][0]["id"] == "1"
    assert result["chunks_used"][0]["content"] == "Фрагмент первый. Текст из источника."
    assert "validation_report" in result
    assert result["validation_report"]["citation_check"] == "ok"
    assert "validation_warning" not in result
    assert result["status"] == "ok"


@pytest.mark.asyncio()
async def test_ainvoke_with_postprocess_invalid_refs_adds_validation_warning(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При ответе с невалидной ссылкой [99] в result есть validation_warning и validation_report с invalid_refs."""
    cfg = _make_postprocess_config(validation_report_in_response=True)
    mock_llm.ainvoke.return_value = MagicMock(
        content="Ответ со ссылкой [99], которой нет в контексте."
    )

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert result["validation_report"]["citation_check"] == "invalid_refs"
    assert 99 in result["validation_report"]["invalid_ref_numbers"]
    assert "validation_warning" in result
    assert "problematic_places" in result["validation_warning"]
    assert any("99" in p for p in result["validation_warning"]["problematic_places"])
    assert result["status"] == "format_error"


@pytest.mark.asyncio()
async def test_ainvoke_with_postprocess_quote_not_found_adds_validation_warning(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При rag_validate_quotes и ответе с «цитатой» не из чанка — quote_check=quote_not_found и validation_warning."""
    cfg = _make_postprocess_config(
        validate_citations=True,
        validate_quotes=True,
        validation_report_in_response=True,
    )
    # Цитата «выдуманная фраза не из чанков» не совпадает с текстом двух чанков; ссылки [1],[2] валидны
    mock_llm.ainvoke.return_value = MagicMock(
        content="Ответ по контексту [1] и [2] с цитатой «выдуманная фраза не из чанков»."
    )

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert result["validation_report"]["quote_check"] == "quote_not_found"
    assert result["validation_report"]["citation_check"] == "ok"
    assert "validation_warning" in result
    assert "problematic_places" in result["validation_warning"]
    assert any("цитат" in p.lower() or "quote" in p.lower() for p in result["validation_warning"]["problematic_places"])
    assert result["status"] == "format_error"


@pytest.mark.asyncio()
async def test_ainvoke_with_postprocess_refine_loop_calls_llm_twice(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При rag_enable_self_refine и первом ответе с invalid_refs вызывается refine — LLM вызывается дважды."""
    cfg = _make_postprocess_config(
        validation_report_in_response=True,
        enable_self_refine=True,
        max_refine_attempts=1,
    )
    mock_llm.ainvoke.side_effect = [
        MagicMock(content="Ответ со ссылкой [99]."),
        MagicMock(content="Исправленный ответ [1]."),
    ]

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert mock_llm.ainvoke.call_count == 2
    assert result["refine_used"] is True
    assert result["refine_attempts"] == 1
    assert result["quality_gate_status"] == "ok"
    assert result["result"] == "Исправленный ответ [1]."
    assert result["validation_report"]["citation_check"] == "ok"
    assert result["status"] == "ok"


def test_build_chunks_used() -> None:
    """build_chunks_used возвращает список с id, content, source, metadata."""
    docs = [
        Document(page_content="Чанк A", metadata={"source": "s1"}),
        Document(page_content="Чанк B", metadata={"title": "t2"}),
    ]
    out = build_chunks_used(docs)
    assert len(out) == 2
    assert out[0]["id"] == "1"
    assert out[0]["content"] == "Чанк A"
    assert out[0]["source"] == "s1"
    assert out[1]["id"] == "2"
    assert out[1]["content"] == "Чанк B"
    assert out[1]["source"] == "t2"


@pytest.mark.asyncio()
async def test_ainvoke_with_expander_deps_merges_to_one_fragment(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При expander_deps и rag_add_neighbor_chunks мок expander склеивает два документа в один;
    в result один source_document, контекст содержит один «Фрагмент 1», контракт [1] сохраняется."""
    from unittest.mock import patch

    cfg = _make_postprocess_config(validation_report_in_response=True)
    cfg.rag_add_neighbor_chunks = True
    mock_llm.ainvoke.return_value = MagicMock(content="Ответ по контексту [1].")

    merged_doc = Document(
        page_content="Фрагмент первый. Текст из источника.\n\nФрагмент второй. Ещё текст.",
        metadata={"chunk_ids": ["id1", "id2"], "base_chunk_ids": ["id1", "id2"], "score": 0.9},
    )

    with patch(
        "kirana.rag.chain.expand_and_merge_chunks",
        new_callable=AsyncMock,
    ) as mock_expand:
        mock_expand.return_value = [merged_doc]
        chain = RAGChain(
            retriever=mock_retriever_two_docs,
            llm=mock_llm,
            return_source_documents=True,
            postprocess_config=cfg,
        )
        result = await chain.ainvoke(
            query="Вопрос?",
            expander_deps={"chunk_repo": MagicMock(), "es_client": MagicMock()},
        )

    assert mock_expand.called
    assert len(result["source_documents"]) == 1
    assert result["source_documents"][0].page_content == merged_doc.page_content
    assert len(result["chunks_used"]) == 1
    assert result["chunks_used"][0]["id"] == "1"
    assert result["result"] == "Ответ по контексту [1]."
    assert result["validation_report"]["citation_check"] == "ok"
    assert result["status"] == "ok"


@pytest.mark.asyncio()
async def test_ainvoke_with_hierarchical_context_uses_markdown_and_ordered_docs(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При rag_use_hierarchical_context и hierarchical_context_deps вызываются fetch и build_hierarchical_context;
    в result один source_document, контекст содержит заголовки, контракт [1] сохраняется."""
    from unittest.mock import AsyncMock, patch

    cfg = _make_postprocess_config(validation_report_in_response=True)
    cfg.rag_use_hierarchical_context = True
    mock_llm.ainvoke.return_value = MagicMock(content="Ответ по контексту [1].")

    fixed_md = (
        '# Документ: "TestDoc"\n\n*summary*\n\n## Раздел: "S1"\n\n> **Фрагмент 1**\n> merged text'
    )
    fixed_doc = Document(page_content="merged text", metadata={"chunk_id": "c1", "score": 0.9})

    with (
        patch(
            "kirana.rag.chain.fetch_hierarchy_and_summaries",
            new_callable=AsyncMock,
        ) as mock_fetch,
        patch("kirana.rag.chain.build_hierarchical_context") as mock_build,
    ):
        mock_fetch.return_value = MagicMock(by_unit={}, by_doc={})
        mock_build.return_value = (fixed_md, [fixed_doc])
        chain = RAGChain(
            retriever=mock_retriever_two_docs,
            llm=mock_llm,
            return_source_documents=True,
            postprocess_config=cfg,
        )
        result = await chain.ainvoke(
            query="Вопрос?",
            hierarchical_context_deps={
                "unit_repo": MagicMock(),
                "processed_doc_repo": MagicMock(),
                "es_client": MagicMock(),
            },
        )

    assert mock_fetch.called
    assert mock_build.called
    assert len(result["source_documents"]) == 1
    assert result["source_documents"][0].page_content == "merged text"
    assert result["chunks_used"][0]["id"] == "1"
    assert result["result"] == "Ответ по контексту [1]."
    assert result["validation_report"]["citation_check"] == "ok"
    assert result["status"] == "ok"


@pytest.mark.asyncio()
async def test_ainvoke_with_postprocess_no_answer_in_context_sets_context_insufficient(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """Если LLM вернул каноническую фразу нет ответа в контексте — status=context_insufficient."""
    cfg = _make_postprocess_config(validation_report_in_response=True)
    mock_llm.ainvoke.return_value = MagicMock(content=RAG_NO_ANSWER_IN_CONTEXT)

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert result["status"] == "context_insufficient"
    assert result["validation_report"]["citation_check"] == "no_refs"
    assert "validation_warning" in result
    assert "problematic_places" in result["validation_warning"]


@pytest.mark.asyncio()
async def test_ainvoke_with_postprocess_self_refine_recovers_no_refs(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При self-refine и ответе без ссылок происходит уточнение и статус становится ok."""
    cfg = _make_postprocess_config(
        validation_report_in_response=True,
        enable_self_refine=True,
        max_refine_attempts=1,
    )
    mock_llm.ainvoke.side_effect = [
        MagicMock(content="Ответ без ссылок."),
        MagicMock(content="Ответ по контексту [1]."),
    ]

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert mock_llm.ainvoke.call_count == 2
    assert result["refine_used"] is True
    assert result["refine_attempts"] == 1
    assert result["quality_gate_status"] == "ok"
    assert result["status"] == "ok"
    assert result["validation_report"]["citation_check"] == "ok"


@pytest.mark.asyncio()
async def test_quality_gate_stagnation_when_refine_does_not_change_format_errors(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """Если refine не меняет форматные ошибки и max_refine_attempts>=2 — quality_gate_status=stagnation."""
    cfg = _make_postprocess_config(
        validation_report_in_response=True,
        enable_self_refine=True,
        max_refine_attempts=2,
    )
    mock_llm.ainvoke.side_effect = [
        MagicMock(content="Ответ со ссылкой [99]."),
        MagicMock(content="Ответ со ссылкой [99]."),
        MagicMock(content="Ответ со ссылкой [99]."),
    ]

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert mock_llm.ainvoke.call_count == 3
    assert result["refine_used"] is True
    assert result["refine_attempts"] == 2
    assert result["quality_gate_status"] == "stagnation"
    assert result["status"] == "format_error"
    assert result["validation_report"]["citation_check"] == "invalid_refs"
    assert result["validation_report"]["quality_gate_status"] == "stagnation"


@pytest.mark.asyncio()
async def test_quality_gate_failed_when_format_signature_changes(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """Если форматная ошибка меняется между попытками и не исчезает — quality_gate_status=failed."""
    cfg = _make_postprocess_config(
        validation_report_in_response=True,
        enable_self_refine=True,
        max_refine_attempts=2,
    )
    mock_llm.ainvoke.side_effect = [
        MagicMock(content="Ответ со ссылкой [99]."),
        MagicMock(content="Ответ без ссылок."),
        MagicMock(content="Ответ со ссылкой [98]."),
    ]

    chain = RAGChain(
        retriever=mock_retriever_two_docs,
        llm=mock_llm,
        return_source_documents=True,
        postprocess_config=cfg,
    )

    result = await chain.ainvoke(query="Вопрос?")

    assert mock_llm.ainvoke.call_count == 3
    assert result["refine_used"] is True
    assert result["refine_attempts"] == 2
    assert result["quality_gate_status"] == "failed"
    assert result["status"] == "format_error"


# --- User request cleaning ---


@pytest.mark.asyncio()
async def test_ainvoke_with_cleaning_chitchat_skips_retrieval(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При rag_use_request_cleaning и is_chitchat=True retriever не вызывается, только LLM (короткий ответ)."""
    from kirana.rag.schemas import CleanedUserRequest

    cfg = _make_postprocess_config()
    cfg.rag_use_request_cleaning = True
    chitchat_response = MagicMock(content="Пожалуйста, обращайтесь!")
    mock_llm.ainvoke.return_value = chitchat_response

    cleaned_chitchat = CleanedUserRequest(
        is_chitchat=True,
        user_facts=None,
        questions=[],
        standalone_raw_text="Спасибо",
    )

    with patch(
        "kirana.rag.user_request_cleaning.run_request_cleaning", new_callable=AsyncMock
    ) as mock_cleaning:
        mock_cleaning.return_value = cleaned_chitchat
        chain = RAGChain(
            retriever=mock_retriever_two_docs,
            llm=mock_llm,
            return_source_documents=True,
            postprocess_config=cfg,
        )
        result = await chain.ainvoke(query="Спасибо!")

    mock_cleaning.assert_called_once()
    mock_retriever_two_docs.aget_relevant_documents.assert_not_called()
    assert result["source_documents"] == []
    assert result["result"] == "Пожалуйста, обращайтесь!"


@pytest.mark.asyncio()
async def test_ainvoke_with_cleaning_non_chitchat_uses_standalone_raw_text(
    mock_retriever_two_docs,
    mock_llm,
) -> None:
    """При rag_use_request_cleaning и is_chitchat=False retriever вызывается с standalone_raw_text."""
    from kirana.rag.schemas import CleanedUserRequest

    cfg = _make_postprocess_config(validation_report_in_response=True)
    cfg.rag_use_request_cleaning = True
    mock_llm.ainvoke.return_value = MagicMock(content="Ответ по контексту [1].")

    cleaned = CleanedUserRequest(
        is_chitchat=False,
        user_facts="Пользователь спрашивает про кэш.",
        questions=["Какой TTL у Redis?"],
        standalone_raw_text="Пользователь спрашивает про кэш. Какой TTL у Redis?",
    )

    with patch(
        "kirana.rag.user_request_cleaning.run_request_cleaning", new_callable=AsyncMock
    ) as mock_cleaning:
        mock_cleaning.return_value = cleaned
        chain = RAGChain(
            retriever=mock_retriever_two_docs,
            llm=mock_llm,
            return_source_documents=True,
            postprocess_config=cfg,
        )
        result = await chain.ainvoke(query="А какой TTL у него?")

    mock_cleaning.assert_called_once()
    call_args = mock_retriever_two_docs.aget_relevant_documents.call_args
    assert call_args[0][0] == "Пользователь спрашивает про кэш. Какой TTL у Redis?"
    assert len(result["source_documents"]) == 2
    assert "result" in result


@pytest.mark.asyncio()
async def test_ainvoke_with_query_fanout_calls_retriever_fanout_with_structured_question_anchor(
    mock_llm,
) -> None:
    """При rag_enable_query_fanout вызывается aget_relevant_documents_fanout, а rerank_query = structured_question."""
    docs = [Document(page_content="A", metadata={"chunk_id": "1"}), Document(page_content="B", metadata={"chunk_id": "2"})]
    retriever = MagicMock()
    retriever.aget_relevant_documents = AsyncMock(return_value=docs)
    retriever.get_relevant_documents = MagicMock(return_value=docs)
    retriever.aget_relevant_documents_fanout = AsyncMock(return_value=docs)

    # fanout LLM: сначала парафразы (2 строки), затем HyDE
    fanout_llm = MagicMock()
    fanout_llm.ainvoke = AsyncMock(
        side_effect=[
            MagicMock(content="парафраз один\nпарафраз два\n"),
            MagicMock(content="HyDE абзац."),
        ],
    )

    cfg = _make_postprocess_config(validation_report_in_response=False)
    cfg.rag_enable_query_fanout = True
    cfg.rag_num_paraphrases = 2
    cfg.rag_enable_hyde = True
    cfg.rag_fanout_pool_max_candidates = 50

    chain = RAGChain(
        retriever=retriever,
        llm=mock_llm,
        query_fanout_llm=fanout_llm,
        return_source_documents=False,
        postprocess_config=cfg,
    )
    # LLM ответа: достаточно, чтобы не падать на validate_answer (postprocess выключен)
    mock_llm.ainvoke.return_value = MagicMock(content="Ответ [1].")

    await chain.ainvoke(query="исходный вопрос")

    retriever.aget_relevant_documents_fanout.assert_awaited_once()
    args, kwargs = retriever.aget_relevant_documents_fanout.call_args
    projections = args[0]
    assert projections[0] == "исходный вопрос"
    assert "парафраз один" in projections
    assert "парафраз два" in projections
    assert "HyDE абзац." in projections
    assert kwargs["rerank_query"] == "исходный вопрос"
    retriever.aget_relevant_documents.assert_not_called()


@pytest.mark.asyncio()
async def test_build_query_projections_empty_aimessage_content_does_not_use_repr() -> None:
    """Пустой content у AIMessage не заменяется на str(message) — иначе в RAG уходит repr."""
    from langchain_core.messages import AIMessage

    from kirana.rag.chain import _build_query_projections

    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=""))
    cfg = _make_postprocess_config()
    cfg.rag_enable_query_fanout = True
    cfg.rag_num_paraphrases = 2
    cfg.rag_enable_hyde = False

    projections, _ = await _build_query_projections("один запрос на русском", llm=llm, config=cfg)

    assert projections == ["один запрос на русском"]
    assert not any("additional_kwargs" in p for p in projections)


@pytest.mark.asyncio()
async def test_build_query_projections_hyde_empty_aimessage_content_skips_append() -> None:
    """HyDE с пустым ответом не добавляет мусорную проекцию."""
    from langchain_core.messages import AIMessage

    from kirana.rag.chain import _build_query_projections

    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=""))
    cfg = _make_postprocess_config()
    cfg.rag_enable_query_fanout = True
    cfg.rag_num_paraphrases = 0
    cfg.rag_enable_hyde = True

    projections, _ = await _build_query_projections("только база", llm=llm, config=cfg)
    assert projections == ["только база"]


@pytest.mark.asyncio()
async def test_build_query_projections_timing_repro_skips_llm_returns_four() -> None:
    """RAG_FANOUT_TIMING_REPRO: четыре проекции без вызова fan-out LLM."""
    from kirana.rag.chain import _build_query_projections

    llm = MagicMock()
    llm.ainvoke = AsyncMock()
    cfg = _make_postprocess_config()
    cfg.rag_enable_query_fanout = True
    cfg.rag_fanout_timing_repro = True
    cfg.rag_num_paraphrases = 2
    cfg.rag_enable_hyde = True

    projections, timings = await _build_query_projections("базовый запрос", llm=llm, config=cfg)

    assert len(projections) == 4
    assert projections[0] == "базовый запрос"
    assert "[fanout_repro p1]" in projections[1]
    assert "[fanout_repro p2]" in projections[2]
    assert "[fanout_repro hyde]" in projections[3]
    llm.ainvoke.assert_not_called()
    assert timings.get("query_projections_paraphrases_ms") == 0
    assert timings.get("query_projections_hyde_ms") == 0


@pytest.mark.asyncio()
async def test_build_query_projections_list_text_blocks_from_llm() -> None:
    """Мультимодальный список content с type=text разбирается в строку проекций."""
    from kirana.rag.chain import _build_query_projections

    llm = MagicMock()
    llm.ainvoke = AsyncMock(
        return_value=MagicMock(content=[{"type": "text", "text": "вариант альфа\nвариант бета"}]),
    )
    cfg = _make_postprocess_config()
    cfg.rag_enable_query_fanout = True
    cfg.rag_num_paraphrases = 2
    cfg.rag_enable_hyde = False

    projections, _ = await _build_query_projections("x", llm=llm, config=cfg)
    assert projections[0] == "x"
    assert "вариант альфа" in projections
    assert "вариант бета" in projections
