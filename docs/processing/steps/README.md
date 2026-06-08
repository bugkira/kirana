# Processing Pipeline

Главный пайплайн обработки документов.

## Обзор

`pipeline.py` координирует все шаги обработки документа от загрузки до сохранения в базы данных.

## Шаги пайплайна

### 0. Инициализация

Создание записи `SourceDocument` в PostgreSQL.

**Модуль:** `initialization_step.py`

**Действия:**
- Проверка доступности файла
- Создание записи в БД со статусом `pending`
- Возврат `source_id`

### 1. Предобработка

Определение формата файла и извлечение метаданных.

**Модуль:** `preprocessing_step.py`

**Действия:**
- Определение формата файла (по расширению)
- Извлечение метаданных (название, автор, серия)
- Определение языка документа
- Обновление `ProcessedDocContext`

### 2. Парсинг

Извлечение структуры документа и текста.

**Модуль:** `parsing_step.py`

**Действия:**
- Выбор парсера по формату
- Парсинг структуры (части, главы, разделы)
- Извлечение текста с сохранением иерархии
- Возврат списка `StructuredUnitInternal`

### 3. Сохранение структуры

Сохранение `ProcessedDocument` и `StructuralUnit` в PostgreSQL.

**Модуль:** `db_logging_step.py`

#### Зачем отдельный шаг для сохранения структуры?

Сохранение структуры выделено в отдельный шаг, потому что:
- **Зависимости** — чанки ссылаются на `unit_db_id`, поэтому структура должна быть сохранена до чанкинга
- **Изоляция** — логика сохранения изолирована от логики парсинга
- **Тестируемость** — можно тестировать сохранение отдельно от парсинга
- **Логирование** — отдельный шаг позволяет логировать сохранение структуры отдельно

#### Действия:
- Создание записи `ProcessedDocument` с метаданными
- Сохранение всех `StructuralUnit` с установкой `parent_unit_id` (иерархия)
- Обновление `db_id` в объектах `StructuredUnitInternal` (для последующих шагов)
- Обновление `context.processed_doc_id` (для использования в следующих шагах)

#### Особенности:
- Сохранение происходит в транзакции — либо все сохраняется, либо ничего
- Иерархия сохраняется через `parent_unit_id` — позволяет строить дерево структуры
- `db_id` обновляется in-place — объекты `StructuredUnitInternal` модифицируются для последующих шагов

### 4. Чанкинг

Разбиение текста структурных единиц на чанки.

**Модуль:** `chunking_step.py`

**Действия:**
- Фильтрация только листовых узлов (без дочерних единиц)
- Разбиение текста на чанки выбранной стратегией
- Создание объектов `TextFragment`
- Подсчет токенов

**Стратегии:**
- `recursive_character` — рекурсивное разбиение по символам
- `token_overlap` — разбиение по токенам с перекрытием

### 5. Векторизация

Создание векторных представлений для чанков.

**Модуль:** `vectorization_step.py`

**Действия:**
- Векторизация всех `TextFragment`
- Опционально: векторизация структурных единиц
- Сохранение векторов в объектах

**Модели:**
- По умолчанию: `sentence-transformers/all-MiniLM-L6-v2`
- Многоязычный: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

### 6. Обогащение

Генерация резюме для чанков через LLM.

**Модуль:** `enrichment_step.py`

**Действия:**
- Генерация резюме для каждого чанка через LLM
- Сохранение резюме в поле `summary` объекта `TextFragment`
- Поддержка OpenAI и Ollama

**Реализовано:**
- ✅ Суммаризация чанков через LLM
- ✅ Сохранение резюме в Elasticsearch

**В планах:**
- NER для всех чанков
- Поиск внутренних ссылок между чанками

### 7. Сохранение резюме перед RAPTOR

Сохранение chunks в PostgreSQL и их резюме в Elasticsearch перед RAPTOR.

**Модуль:** `storage_step.py` (функция `save_chunks_and_summaries_for_raptor`)

**Действия:**
- Сохранение chunks в PostgreSQL (если еще не сохранены)
- Сохранение резюме чанков в Elasticsearch
- Это нужно, чтобы RAPTOR мог найти резюме чанков в ES

### 8. RAPTOR

Иерархическая суммаризация структурных единиц.

**Модуль:** `raptor_step.py`

**Действия:**
- Получение всех структурных единиц документа
- Построение дерева иерархии
- Нахождение листовых узлов
- Для листовых узлов: сбор резюме их чанков → генерация резюме узла
- Рекурсивно вверх: для каждого родителя сбор резюме дочерних → генерация резюме родителя
- Сохранение всех резюме в Elasticsearch

**Алгоритм:**
1. Получить все структурные единицы документа
2. Найти листовые узлы (без дочерних)
3. Для каждого листового узла: собрать резюме его чанков из ES → сгенерировать резюме узла
4. Рекурсивно вверх: для каждого родителя собрать резюме дочерних → сгенерировать резюме родителя
5. Сохранить все резюме в Elasticsearch

### 8.5. Векторизация резюме юнитов (Qdrant)

Выполняется **только** при полном режиме пайплайна (`process_only_chunks=False`), **после** шага 8 (RAPTOR), до финального сохранения.

**Суть:** в ту же коллекцию Qdrant, что и чанки, добавляются точки для **структурных единиц** с вектором, посчитанным по **тексту RAPTOR-резюме** (а не по полному тексту главы — иначе truncation ломает смысл вектора). В payload задаётся, например, `object_type: "unit"`, идентификаторы документа/юнита, при необходимости текст резюме для горячего контура.

**Модуль:** `unit_vectorization_and_storage_step.py` (и связка с пайплайном в `pipeline.py`).

**Код:** `src/kirana/processing/steps/unit_vectorization_and_storage_step.py`, вызовы из `src/kirana/processing/pipeline.py`. Сводка потоков данных: [pipeline_storage_summary.md](../pipeline_storage_summary.md).

### 9. Сохранение

Сохранение всех данных в базы данных.

**Модуль:** `storage_step.py`

**Действия:**
- Сохранение чанков в PostgreSQL
- Индексация текста чанков в Elasticsearch
- Сохранение векторов в Qdrant
- Сохранение результатов обогащения (NER, ссылки, резюме)

## Конфигурация

### ProcessingPipelineConfig

```python
class ProcessingPipelineConfig:
    qdrant_chunk_collection_name: str = "kirana_chunks_default"
    chunker_strategy: str = "recursive_character"
    chunk_size: int = 500
    chunk_overlap: int = 50
    keep_separator: bool = False
    vectorizer_model: Optional[str] = None
    process_only_chunks: bool = True
```

### Параметры

- `qdrant_chunk_collection_name` — имя коллекции в Qdrant
- `chunker_strategy` — стратегия чанкинга
- `chunk_size` — размер чанка
- `chunk_overlap` — перекрытие чанков
- `keep_separator` — сохранять ли разделители
- `vectorizer_model` — модель векторизации (None = дефолт)
- `process_only_chunks` — обрабатывать только чанки (не юниты)

## Обработка ошибок

Пайплайн обрабатывает ошибки на каждом шаге:

1. **Инициализация** — если файл недоступен, пайплайн не запускается
2. **Предобработка** — если формат не поддерживается, выбрасывается `UnsupportedFormatError`
3. **Парсинг** — если парсинг не удался, выбрасывается `ParsingError`
4. **Сохранение** — если сохранение не удалось, выбрасывается `StorageError`

При любой ошибке:
- Статус документа обновляется на `failed`
- Сообщение об ошибке сохраняется в `error_message`
- Исключение пробрасывается дальше

## Статусы обработки

- `pending` — ожидает обработки
- `processing` — в процессе обработки
- `completed` — успешно обработан
- `failed` — ошибка обработки

## Пример использования

```python
from src.kirana.processing.pipeline import (
    run_processing_pipeline,
    ProcessingPipelineConfig
)

config = ProcessingPipelineConfig(
    chunker_strategy="recursive_character",
    chunk_size=500,
    chunk_overlap=50,
    vectorizer_model="sentence-transformers/all-MiniLM-L6-v2"
)

source_id, status = await run_processing_pipeline(
    filepath="/path/to/book.fb2",
    pipeline_config=config,
    source_doc_repo=source_doc_repo,
    processed_doc_repo=processed_doc_repo,
    structural_unit_repo=structural_unit_repo,
    chunk_pg_repo=chunk_repo,
    es_client=es_client,
    vector_db_client=vector_db_client
)

if status == ProcessingStatus.COMPLETED:
    print(f"Document {source_id} processed successfully")
else:
    print(f"Document {source_id} processing failed")
```

## Асинхронная обработка

Пайплайн может быть запущен асинхронно через Celery:

```python
from src.kirana.tasks.document_processing import process_document_task

result = process_document_task.delay(
    filepath="/path/to/book.fb2",
    chunk_size=500,
    chunk_overlap=50
)
```

## Тестирование

Тесты находятся в `tests/processing/test_pipeline.py`.
