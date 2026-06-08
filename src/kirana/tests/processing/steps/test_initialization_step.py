# tests/processing/steps/test_initialization_step.py

from pathlib import Path
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

# Импортируем DTO и репозитории
from kirana.database import schemas as db_schemas
from kirana.database.exceptions import DatabaseError

# Чтобы не путать с pytest NotFoundError
from kirana.database.postgres.repositories import SourceDocumentRepository
from kirana.processing.common.models import ProcessingStatus

# Импортируем кастомные исключения
from kirana.processing.exceptions import FileAccessError, ProcessingError

# Импортируем функции для тестирования
from kirana.processing.steps.initialization_step import (
    initialize_processing,
    mark_as_completed,
    mark_as_failed,
    mark_as_processing,
)

# --- Тесты для initialize_processing ---


@pytest.mark.asyncio()
@pytest.mark.integration()
async def test_initialize_processing_success(
    tmp_path: Path,  # Встроенная фикстура pytest для временной директории
    source_doc_repo: SourceDocumentRepository,  # Фикстура из conftest.py для PG
) -> None:
    """Тест: Успешная инициализация обработки существующего файла."""
    test_file_content = "dummy content"
    test_file = tmp_path / "test_document.txt"
    test_file.write_text(test_file_content)

    source_id, filepath_out = await initialize_processing(
        filepath=str(test_file), source_doc_repo=source_doc_repo
    )

    assert isinstance(source_id, UUID)
    assert Path(filepath_out).exists()
    assert Path(filepath_out).name == "test_document.txt"

    # Проверяем, что запись в БД действительно создана (репозиторий ее вернет)
    created_doc = await source_doc_repo.get(source_id=source_id)
    assert created_doc is not None
    assert created_doc.source_id == source_id
    assert created_doc.filepath == str(test_file.resolve())
    assert created_doc.original_filename == "test_document.txt"
    assert created_doc.original_format == "txt"
    # Статус пока не проверяем здесь, его обновляет следующая функция пайплайна
    # или дефолт в БД


@pytest.mark.asyncio()
async def test_initialize_processing_file_not_found(
    source_doc_repo: SourceDocumentRepository,
) -> None:
    """Тест: Ошибка FileAccessError, если файл не найден."""
    non_existent_filepath = "/tmp/this/file/does/not/exist/at/all.txt"

    with pytest.raises(FileAccessError) as exc_info:
        await initialize_processing(filepath=non_existent_filepath, source_doc_repo=source_doc_repo)
    assert non_existent_filepath in str(exc_info.value)


@pytest.mark.asyncio()
async def test_initialize_processing_db_error(
    tmp_path: Path,
    source_doc_repo_mock_db_error: SourceDocumentRepository,  # Мокнутая фикстура
) -> None:
    """
    Тест: Ошибка DatabaseError пробрасывается, если репозиторий не может создать запись.
    Для этого нужна мокнутая версия репозитория.
    """
    test_file = tmp_path / "test_doc.txt"
    test_file.write_text("content")

    with pytest.raises(DatabaseError) as exc_info:
        await initialize_processing(
            filepath=str(test_file),
            source_doc_repo=source_doc_repo_mock_db_error,  # Используем мок
        )
    assert "Mocked DB error on create" in str(exc_info.value)


# --- Тесты для функций обновления статуса ---


@pytest_asyncio.fixture  # Используем декоратор для async fixture
async def dummy_source_doc(
    source_doc_repo: SourceDocumentRepository,
) -> db_schemas.SourceDocumentRead:  # Тип возврата остается
    """Асинхронная фикстура для создания временного SourceDocument."""
    doc_in = db_schemas.SourceDocumentCreate(filepath="/tmp/dummy_status_test_async.txt")
    created = await source_doc_repo.create(doc_in=doc_in)
    if not created:
        pytest.fail("Не удалось создать dummy_source_doc в асинхронной фикстуре")
    return created


@pytest.mark.asyncio()
@pytest.mark.integration()
async def test_mark_as_processing_success(
    source_doc_repo: SourceDocumentRepository,
    dummy_source_doc: db_schemas.SourceDocumentRead,
) -> None:
    """Тест: Успешное обновление статуса на PROCESSING."""
    source_id = dummy_source_doc.source_id

    await mark_as_processing(source_id=source_id, source_doc_repo=source_doc_repo)

    updated_doc = await source_doc_repo.get(source_id=source_id)
    assert updated_doc is not None
    assert updated_doc.processing_status == ProcessingStatus.PROCESSING.value


@pytest.mark.asyncio()
@pytest.mark.integration()
async def test_mark_as_completed_success(
    source_doc_repo: SourceDocumentRepository,
    dummy_source_doc: db_schemas.SourceDocumentRead,
) -> None:
    """Тест: Успешное обновление статуса на COMPLETED."""
    source_id = dummy_source_doc.source_id
    await mark_as_completed(source_id=source_id, source_doc_repo=source_doc_repo)
    updated_doc = await source_doc_repo.get(source_id=source_id)
    assert updated_doc is not None
    assert updated_doc.processing_status == ProcessingStatus.COMPLETED.value


@pytest.mark.asyncio()
@pytest.mark.integration()
async def test_mark_as_failed_success(
    source_doc_repo: SourceDocumentRepository,
    dummy_source_doc: db_schemas.SourceDocumentRead,
) -> None:
    """Тест: Успешное обновление статуса на FAILED с сообщением."""
    source_id = dummy_source_doc.source_id
    error_msg = "Test failure reason"

    await mark_as_failed(
        source_id=source_id, error_message=error_msg, source_doc_repo=source_doc_repo
    )

    updated_doc = await source_doc_repo.get(source_id=source_id)
    assert updated_doc is not None
    assert updated_doc.processing_status == ProcessingStatus.FAILED.value
    assert updated_doc.error_message == error_msg


@pytest.mark.asyncio()
async def test_mark_status_doc_not_found(
    source_doc_repo: SourceDocumentRepository,
) -> None:
    """Тест: Ошибка CustomNotFoundError при обновлении статуса несуществующего документа."""
    non_existent_id = uuid4()

    with pytest.raises(
        ProcessingError
    ) as exc_info_proc:  # Ожидаем это исключение от mark_as_processing
        await mark_as_processing(source_id=non_existent_id, source_doc_repo=source_doc_repo)
    assert str(non_existent_id) in str(exc_info_proc.value)

    # Аналогично можно проверить для _completed и _failed, если нужно
    # (логика там схожа, CustomNotFoundError будет выброшен, если репо не находит документ для update)
