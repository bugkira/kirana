# tests/tasks/test_document_processing.py

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from kirana.processing.exceptions import ProcessingError
from kirana.tasks.document_processing import DatabaseTask


def _consume_coro_in_fresh_loop(coro: object) -> object:
    """Имитация `loop.run_until_complete`: иначе корутина от `_run_pipeline` не await'ится и даёт warning при gc."""
    if asyncio.iscoroutine(coro) or asyncio.isfuture(coro):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()
    return coro


class TestDatabaseTask:
    """Тесты для DatabaseTask."""

    @patch("kirana.tasks.document_processing.db_session_manager")
    def test_db_session_manager_lazy_init(self, mock_db_manager: MagicMock) -> None:
        """Тест ленивой инициализации менеджера сессий (менеджер подменён, чтобы не дергать реальный init)."""
        mock_db_manager._session_factory = None
        task = DatabaseTask()
        # Первый вызов должен «инициализировать» (присвоить мок)
        manager1 = task.db_session_manager
        # Второй вызов должен вернуть тот же объект
        manager2 = task.db_session_manager
        assert manager1 is manager2
        assert manager1 is mock_db_manager


class TestProcessDocumentTask:
    """Тесты для process_document_task.

    Примечание: Celery задачи тестируются через .apply() для синхронного выполнения
    или через мокирование Celery для изоляции логики.
    """

    @patch("kirana.tasks.document_processing._run_pipeline", new_callable=AsyncMock)
    @patch("kirana.tasks.document_processing.VectorDBClient")
    @patch("kirana.tasks.document_processing.ElasticsearchClient")
    @patch("kirana.tasks.document_processing.db_session_manager")
    @patch("kirana.tasks.document_processing.asyncio")
    def test_process_document_task_success(
        self,
        mock_asyncio: MagicMock,
        mock_db_manager: MagicMock,
        mock_es_client_class: MagicMock,
        mock_vector_client_class: MagicMock,
        mock_run_pipeline: AsyncMock,
    ) -> None:
        """Тест успешной обработки документа."""
        from kirana.tasks.document_processing import process_document_task

        # Настройка моков
        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_asyncio.set_event_loop = MagicMock()
        mock_asyncio.all_tasks.return_value = []

        mock_session = AsyncMock()
        mock_db_manager._session_factory = MagicMock()
        mock_db_manager.get_session.return_value.__aenter__.return_value = mock_session
        mock_db_manager.get_session.return_value.__aexit__.return_value = None

        mock_es_client = MagicMock()
        mock_es_client_class.return_value = mock_es_client

        mock_vector_client = MagicMock()
        mock_vector_client.close = AsyncMock()
        mock_vector_client_class.return_value = mock_vector_client

        source_id = uuid4()
        status_mock = MagicMock()
        status_mock.value = "completed"
        mock_run_pipeline.return_value = (source_id, status_mock)
        mock_loop.run_until_complete.side_effect = _consume_coro_in_fresh_loop

        # Вызов задачи через .apply() для синхронного выполнения
        result = process_document_task.apply(
            args=("/test/file.fb2",),
            kwargs={"source_id": source_id},
        )

        # Проверки
        assert result.result["source_id"] == str(source_id)
        assert result.result["status"] == "completed"
        assert result.result["error"] is None
        # close() может вызываться внутри run_pipeline/finally в другом контексте — не проверяем

    @patch("kirana.tasks.document_processing._update_document_status_failed", new_callable=AsyncMock)
    @patch("kirana.tasks.document_processing._run_pipeline", new_callable=AsyncMock)
    @patch("kirana.tasks.document_processing.VectorDBClient")
    @patch("kirana.tasks.document_processing.ElasticsearchClient")
    @patch("kirana.tasks.document_processing.db_session_manager")
    @patch("kirana.tasks.document_processing.asyncio")
    def test_process_document_task_processing_error(
        self,
        mock_asyncio: MagicMock,
        mock_db_manager: MagicMock,
        mock_es_client_class: MagicMock,
        mock_vector_client_class: MagicMock,
        mock_run_pipeline: AsyncMock,
        mock_update_failed: AsyncMock,
    ) -> None:
        """Тест обработки ProcessingError."""
        from kirana.tasks.document_processing import process_document_task

        # Настройка моков
        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_asyncio.set_event_loop = MagicMock()
        mock_asyncio.all_tasks.return_value = []

        mock_session = AsyncMock()
        mock_db_manager._session_factory = MagicMock()
        mock_db_manager.get_session.return_value.__aenter__.return_value = mock_session
        mock_db_manager.get_session.return_value.__aexit__.return_value = None

        mock_es_client = MagicMock()
        mock_es_client_class.return_value = mock_es_client

        mock_vector_client = MagicMock()
        mock_vector_client.close = AsyncMock()
        mock_vector_client_class.return_value = mock_vector_client

        source_id = uuid4()
        error = ProcessingError("Test error", source_id=str(source_id))
        mock_run_pipeline.side_effect = error
        mock_update_failed.return_value = None
        mock_loop.run_until_complete.side_effect = _consume_coro_in_fresh_loop

        # Вызов задачи
        result = process_document_task.apply(
            args=("/test/file.fb2",),
            kwargs={"source_id": source_id},
        )

        # Проверки
        assert result.result["source_id"] == str(source_id)
        assert result.result["status"] == "failed"
        assert result.result["error"] == "Test error"
