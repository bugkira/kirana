# tests/api/test_rag.py

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import status


@pytest.mark.asyncio()
async def test_rag_query_success(async_client, sample_rag_request) -> None:
    """Тест успешного RAG запроса."""
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from kirana.api.main import app, get_rag_chain
    from langchain_core.documents import Document

    # Мокаем RAG цепочку
    mock_chain = AsyncMock()
    mock_chain.ainvoke = AsyncMock(
        return_value={
            "result": "Машинное обучение - это метод обучения компьютеров на данных.",
            "source_documents": [
                Document(
                    page_content="Текст документа",
                    metadata={
                        "chunk_id": str(uuid4()),
                        "score": 0.95,
                    },
                )
            ],
        }
    )

    # Переопределяем dependency
    app.dependency_overrides[get_rag_chain] = lambda: mock_chain

    try:
        response = await async_client.post(
            "/api/v1/rag/query",
            json=sample_rag_request,
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "query" in data
        assert data["query"] == sample_rag_request["query"]
        assert isinstance(data["sources"], list)
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.asyncio()
async def test_rag_query_lightrag_not_available_returns_503(async_client) -> None:
    """Если LightRAG не инициализирован, endpoint должен вернуть 503."""
    response = await async_client.post(
        "/api/v1/rag/query_lightrag",
        json={"query": "Вопрос", "mode": "rag"},
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


@pytest.mark.asyncio()
async def test_rag_query_lightrag_success(async_client) -> None:
    """Успешный ответ LightRAG маппится в RAGQueryResponse."""
    from unittest.mock import AsyncMock

    from kirana.api.dependencies import get_lightrag_client
    from kirana.api.main import app
    from kirana.integrations.lightrag.schemas import LightRAGQueryResponse

    mock_client = AsyncMock()
    mock_client.query = AsyncMock(
        return_value=LightRAGQueryResponse.model_validate(
            {
                "answer": "Ответ LightRAG",
                "sources": [
                    {
                        "id": "s1",
                        "score": 0.9,
                        "text": "Фрагмент",
                        "metadata": {"chunk_id": "00000000-0000-0000-0000-000000000000"},
                    }
                ],
            }
        ),
    )

    app.dependency_overrides[get_lightrag_client] = lambda: mock_client
    try:
        response = await async_client.post(
            "/api/v1/rag/query_lightrag",
            json={"query": "Вопрос", "mode": "rag", "top_k": 5},
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["answer"] == "Ответ LightRAG"
        assert data["query"] == "Вопрос"
        assert isinstance(data["sources"], list)
        assert len(data["sources"]) == 1
    finally:
        app.dependency_overrides.pop(get_lightrag_client, None)


@pytest.mark.asyncio()
async def test_rag_query_lightrag_request_error_maps_to_502(async_client) -> None:
    """Ошибки сети от LightRAG должны возвращать 502."""
    from unittest.mock import AsyncMock

    import httpx

    from kirana.api.dependencies import get_lightrag_client
    from kirana.api.main import app

    mock_client = AsyncMock()
    mock_client.query = AsyncMock(side_effect=httpx.RequestError("boom", request=httpx.Request("POST", "http://x")))
    app.dependency_overrides[get_lightrag_client] = lambda: mock_client
    try:
        response = await async_client.post(
            "/api/v1/rag/query_lightrag",
            json={"query": "Вопрос", "mode": "rag"},
        )
        assert response.status_code == status.HTTP_502_BAD_GATEWAY
    finally:
        app.dependency_overrides.pop(get_lightrag_client, None)


@pytest.mark.asyncio()
async def test_rag_query_lightrag_timeout_maps_to_504(async_client) -> None:
    """Таймаут LightRAG должен возвращать 504."""
    from unittest.mock import AsyncMock

    import httpx

    from kirana.api.dependencies import get_lightrag_client
    from kirana.api.main import app

    mock_client = AsyncMock()
    mock_client.query = AsyncMock(side_effect=httpx.TimeoutException("timeout"))
    app.dependency_overrides[get_lightrag_client] = lambda: mock_client
    try:
        response = await async_client.post(
            "/api/v1/rag/query_lightrag",
            json={"query": "Вопрос", "mode": "rag"},
        )
        assert response.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    finally:
        app.dependency_overrides.pop(get_lightrag_client, None)


@pytest.mark.asyncio()
async def test_rag_query_deep_research_mode_routes(async_client) -> None:
    """mode=deep_research должен маршрутизироваться в оркестратор."""
    from unittest.mock import AsyncMock, patch
    from uuid import uuid4

    from kirana.api.main import app, get_rag_chain
    from langchain_core.documents import Document

    mock_chain = AsyncMock()
    # orchestrator зависит от rag_chain.retriever и rag_chain.llm, но в этом тесте мы патчим run()
    mock_chain.retriever = AsyncMock()
    mock_chain.llm = AsyncMock()
    mock_chain._postprocess_config = None
    app.dependency_overrides[get_rag_chain] = lambda: mock_chain

    mocked_result = {
        "result": "Ответ deep research.",
        "source_documents": [
            Document(
                page_content="Фрагмент",
                metadata={"chunk_id": str(uuid4()), "score": 0.9},
            )
        ],
        "status": "ok",
        "deep_research_trace_light": [
            {"iteration": 0, "summary": "iter=0 ...", "summary_dict": {"iteration": 0, "next_action": "replan"}},
        ],
    }

    with patch(
        "kirana.api.routers.rag.DeepResearchOrchestrator.run",
        new=AsyncMock(return_value=mocked_result),
    ):
        try:
            response = await async_client.post(
                "/api/v1/rag/query",
                json={"query": "Вопрос", "mode": "deep_research"},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["answer"] == "Ответ deep research."
            assert data["status"] == "ok"
            assert isinstance(data["sources"], list)
            assert isinstance(data.get("deep_research_trace_light"), list)
        finally:
            app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.asyncio()
async def test_rag_query_invalid_query(async_client) -> None:
    """Тест RAG запроса с невалидным запросом."""
    invalid_request = {
        "query": "",  # Пустой запрос
        "top_k": 5,
    }

    response = await async_client.post(
        "/api/v1/rag/query",
        json=invalid_request,
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.asyncio()
async def test_rag_query_rag_not_available(async_client, sample_rag_request) -> None:
    """Тест RAG запроса когда RAG недоступен."""
    from fastapi import HTTPException
    from kirana.api.main import app, get_rag_chain

    # Переопределяем dependency, чтобы выбрасывать ошибку
    def raise_error():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG chain not initialized",
        )

    app.dependency_overrides[get_rag_chain] = raise_error

    try:
        response = await async_client.post(
            "/api/v1/rag/query",
            json=sample_rag_request,
        )

        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.asyncio()
async def test_rag_query_with_custom_top_k(async_client) -> None:
    """Тест RAG запроса с кастомным top_k."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_rag_chain

    request = {
        "query": "test query",
        "top_k": 10,
    }

    mock_chain = AsyncMock()
    mock_chain.ainvoke = AsyncMock(
        return_value={
            "result": "Answer",
            "source_documents": [],
        }
    )

    app.dependency_overrides[get_rag_chain] = lambda: mock_chain

    try:
        response = await async_client.post(
            "/api/v1/rag/query",
            json=request,
        )

        assert response.status_code == status.HTTP_200_OK
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.asyncio()
async def test_rag_query_empty_context_returns_canonical_phrase(async_client, sample_rag_request) -> None:
    """При 0 чанков цепочка возвращает каноническую фразу; API отдаёт её в answer и пустые sources."""
    from kirana.api.main import app, get_rag_chain
    from kirana.rag.constants import RAG_NO_ANSWER_EMPTY_CONTEXT

    mock_chain = AsyncMock()
    mock_chain.ainvoke = AsyncMock(
        return_value={
            "result": RAG_NO_ANSWER_EMPTY_CONTEXT,
            "source_documents": [],
        }
    )

    app.dependency_overrides[get_rag_chain] = lambda: mock_chain

    try:
        response = await async_client.post(
            "/api/v1/rag/query",
            json=sample_rag_request,
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["answer"] == RAG_NO_ANSWER_EMPTY_CONTEXT
        assert data["sources"] == []
        assert data["query"] == sample_rag_request["query"]
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.asyncio()
async def test_rag_query_passes_filter_metadata_and_top_k(async_client) -> None:
    """RAG endpoint передаёт filter_metadata и top_k в цепочку."""
    from unittest.mock import AsyncMock, patch
    from uuid import uuid4

    from kirana.api.main import app, get_rag_chain
    from kirana.config import settings
    from langchain_core.documents import Document

    source_id = str(uuid4())
    mock_chain = AsyncMock()
    mock_chain.ainvoke = AsyncMock(
        return_value={
            "result": "Ответ по документу.",
            "source_documents": [
                Document(
                    page_content="Фрагмент",
                    metadata={"chunk_id": str(uuid4()), "score": 0.9},
                )
            ],
        }
    )

    app.dependency_overrides[get_rag_chain] = lambda: mock_chain

    with patch.object(settings, "rag_auto_entity_linking", False):
        try:
            response = await async_client.post(
                "/api/v1/rag/query",
                json={
                    "query": "О чём этот документ?",
                    "top_k": 7,
                    "filter_metadata": {"source_id": source_id},
                },
            )
            assert response.status_code == 200
            mock_chain.ainvoke.assert_called_once()
            call_kwargs = mock_chain.ainvoke.call_args[1]
            assert call_kwargs.get("filter_metadata") == {"source_id": source_id}
            assert call_kwargs.get("top_k") == 7
        finally:
            app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.asyncio()
async def test_rag_query_query_length_exceeds_limit(async_client) -> None:
    """При превышении rag_max_query_length возвращается 422."""
    from kirana.config import settings

    with patch.object(settings, "rag_max_query_length", 10):
        response = await async_client.post(
            "/api/v1/rag/query",
            json={"query": "Этот запрос длиннее десяти символов"},
        )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    data = response.json()
    assert "лимит" in data.get("detail", "").lower() or "limit" in data.get("detail", "").lower()


@pytest.mark.asyncio()
async def test_rag_query_messages_exceed_limit(async_client) -> None:
    """При превышении rag_max_messages возвращается 422."""
    from kirana.config import settings

    with patch.object(settings, "rag_max_messages", 2):
        response = await async_client.post(
            "/api/v1/rag/query",
            json={
                "messages": [
                    {"role": "user", "content": "Первый вопрос"},
                    {"role": "assistant", "content": "Ответ"},
                    {"role": "user", "content": "Третий вопрос"},
                ],
            },
        )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    data = response.json()
    assert "detail" in data


@pytest.mark.asyncio()
async def test_rag_query_returns_validation_report_and_chunks_used_when_enabled(
    async_client,
    sample_rag_request,
) -> None:
    """При включённом rag_validation_report_in_response в ответе API есть validation_report и chunks_used."""
    from unittest.mock import AsyncMock, patch

    from kirana.api.main import app, get_rag_chain
    from kirana.config import settings

    mock_chain = AsyncMock()
    mock_chain.ainvoke = AsyncMock(
        return_value={
            "result": "Ответ по контексту [1].",
            "source_documents": [],
            "chunks_used": [
                {"id": "1", "content": "Фрагмент первый.", "source": "doc1", "metadata": {}},
            ],
            "validation_report": {
                "citation_check": "ok",
                "invalid_ref_numbers": [],
                "quote_check": "skipped",
                "quote_violations": [],
                "consistency_check": "skipped",
                "nli_violations": [],
            },
        }
    )

    app.dependency_overrides[get_rag_chain] = lambda: mock_chain

    with patch.object(settings, "rag_validation_report_in_response", True):
        try:
            response = await async_client.post(
                "/api/v1/rag/query",
                json=sample_rag_request,
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "validation_report" in data
            assert data["validation_report"]["citation_check"] == "ok"
            assert "chunks_used" in data
            assert len(data["chunks_used"]) == 1
            assert data["chunks_used"][0]["id"] == "1"
            assert data["chunks_used"][0]["content"] == "Фрагмент первый."
        finally:
            app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.asyncio()
async def test_rag_query_auto_entity_linking_sets_entity_ids_any(async_client) -> None:
    """При rag_auto_entity_linking подставляется entity_ids_any в filter_metadata."""
    from kirana.api.dependencies import get_entity_repo
    from kirana.api.main import app, get_rag_chain
    from kirana.config import settings
    from langchain_core.documents import Document

    doc_id = str(uuid4())
    e1 = uuid4()
    e2 = uuid4()

    mock_chain = AsyncMock()
    mock_chain.ainvoke = AsyncMock(
        return_value={
            "result": "Ответ.",
            "source_documents": [],
        },
    )

    mock_entity_repo = SimpleNamespace()
    mock_entity_repo.list_by_document = AsyncMock(
        return_value=[
            SimpleNamespace(
                entity_id=e1,
                canonical_name="Персонаж Альфа",
                aliases=[],
                titles=[],
            ),
            SimpleNamespace(
                entity_id=e2,
                canonical_name="Персонаж Бета",
                aliases=[],
                titles=[],
            ),
        ],
    )

    app.dependency_overrides[get_rag_chain] = lambda: mock_chain
    app.dependency_overrides[get_entity_repo] = lambda: mock_entity_repo

    try:
        with patch.object(settings, "rag_auto_entity_linking", True):
            response = await async_client.post(
                "/api/v1/rag/query",
                json={
                    "query": "Сцена где Персонаж Альфа и Персонаж Бета встречаются на площади",
                    "top_k": 3,
                    "filter_metadata": {"source_id": doc_id},
                },
            )
        assert response.status_code == status.HTTP_200_OK
        mock_entity_repo.list_by_document.assert_awaited_once()
        call_kw = mock_chain.ainvoke.call_args[1]
        fm = call_kw.get("filter_metadata") or {}
        assert "entity_ids_any" in fm
        assert str(e1) in fm["entity_ids_any"]
        assert str(e2) in fm["entity_ids_any"]
        assert "graph_cooccurrence_chunk_ids" not in fm
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)
        app.dependency_overrides.pop(get_entity_repo, None)
