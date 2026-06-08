# Processing модуль

Обработка документов: парсинг, чанкинг, векторизация, обогащение.

## Структура

```
processing/
├── pipeline.py           # Главный пайплайн обработки
├── common/               # Общие модели
│   └── models.py         # Внутренние модели данных
├── parsers/              # Парсеры документов
│   ├── base.py           # Базовый класс парсера
│   └── fb2_parser.py     # Парсер FB2
├── chunkers/             # Разбиение текста на чанки
│   ├── base.py           # Базовый класс chunker
│   ├── recursive_chunker.py      # Рекурсивный chunker (legacy)
│   ├── token_overlap_chunker.py  # Token overlap chunker (legacy)
│   ├── langchain_recursive_chunker.py  # LangChain RecursiveCharacter
│   └── langchain_token_chunker.py     # LangChain TokenTextSplitter
├── vectorizers/          # Векторизация текста
│   ├── base.py           # Базовый класс vectorizer
│   └── embedding_model.py # HuggingFace embeddings
├── steps/                # Шаги пайплайна
│   ├── initialization_step.py    # Инициализация
│   ├── preprocessing_step.py     # Предобработка
│   ├── parsing_step.py           # Парсинг
│   ├── chunking_step.py          # Чанкинг
│   ├── vectorization_step.py    # Векторизация
│   ├── storage_step.py           # Сохранение
│   ├── enrichment_step.py       # Обогащение ✅
│   └── raptor_step.py            # RAPTOR ✅
└── exceptions.py         # Исключения обработки
```

## Пайплайн обработки

Сводка «пайплайн → PostgreSQL / Elasticsearch / Qdrant»: [pipeline_storage_summary.md](pipeline_storage_summary.md).

### Архитектура пайплайна

Пайплайн построен по принципу **step-by-step processing** (пошаговая обработка), где каждый шаг выполняет одну конкретную задачу и передает результат следующему шагу через контекст (`ProcessedDocContext`).

### Почему step-by-step подход?

**Альтернативы:**
- **Монолитная функция** — все в одном месте, сложно тестировать и поддерживать
- **Pipeline с промежуточными состояниями** — сложнее отладка, больше точек отказа
- **Step-by-step** — каждый шаг изолирован, легко тестировать, легко добавлять новые шаги

**Преимущества:**
- Изоляция шагов — ошибка в одном шаге не ломает другие
- Тестируемость — каждый шаг можно тестировать отдельно
- Расширяемость — легко добавлять новые шаги (например, NER, ссылки)
- Отладка — легко понять, на каком шаге произошла ошибка
- Переиспользование — шаги можно использовать в других контекстах

### Контекст обработки

`ProcessedDocContext` — это объект, который передается между шагами и содержит:
- `source_id` — ID исходного документа
- `filepath` — путь к файлу
- `processed_doc_id` — ID обработанного документа (после сохранения)
- `detected_format` — определенный формат
- `extracted_metadata` — извлеченные метаданные
- `language` — определенный язык

Контекст позволяет шагам получать информацию от предыдущих шагов без явной передачи параметров.

### Dependency Injection

Все зависимости (репозитории, клиенты БД) передаются явно в функцию `run_processing_pipeline`. Это позволяет:
- Легко тестировать пайплайн с моками
- Использовать разные реализации (например, тестовые БД)
- Не зависеть от глобального состояния

### Обработка ошибок

Пайплайн использует иерархию исключений:
- `ProcessingError` — общая ошибка обработки
- `FileAccessError` — ошибка доступа к файлу
- `UnsupportedFormatError` — неподдерживаемый формат
- `ParsingError` — ошибка парсинга
- `StorageError` — ошибка сохранения
- `EnrichmentError` — ошибка обогащения

При ошибке на любом шаге:
1. Ошибка логируется с контекстом
2. Статус документа обновляется на `FAILED`
3. Исключение пробрасывается выше для обработки

### Обзор

Пайплайн обработки документов состоит из следующих шагов:

1. **Инициализация** — создание `SourceDocument` в БД
2. **Предобработка** — определение формата, извлечение метаданных
3. **Парсинг** — извлечение структуры и текста
4. **Сохранение структуры** — сохранение `ProcessedDocument` и `StructuralUnit` в БД
5. **Чанкинг** — разбиение текста на чанки
6. **Векторизация** — создание векторных представлений
7. **Обогащение** — суммаризация чанков ✅ (NER и ссылки - в планах)
8. **RAPTOR** — иерархическая суммаризация ✅
9. **Сохранение** — сохранение чанков, векторов, результатов обогащения

### Порядок выполнения и зависимости

Шаги выполняются строго последовательно, т.к. каждый шаг зависит от результатов предыдущих:

1. **Инициализация** → создает `SourceDocument`, получает `source_id`
2. **Предобработка** → определяет формат, извлекает метаданные (нужен `source_id`)
3. **Парсинг** → извлекает структуру (нужен формат из предобработки)
4. **Сохранение структуры** → сохраняет `ProcessedDocument` и `StructuralUnit` (нужны метаданные и структура)
5. **Чанкинг** → разбивает текст на чанки (нужны `unit_db_id` из сохранения структуры)
6. **Векторизация** → создает векторы (нужны чанки)
7. **Обогащение** → генерирует резюме (нужны чанки и LLM)
8. **RAPTOR** → иерархическая суммаризация (нужны структурные единицы и LLM)
9. **Сохранение** → сохраняет все в БД (нужны все предыдущие результаты)

### Асинхронность

Весь пайплайн асинхронный (`async/await`), что позволяет:
- Параллельно обрабатывать несколько документов
- Не блокировать event loop при I/O операциях (БД, файлы)
- Эффективно использовать ресурсы

### Ограничения

- **Память** — большие документы могут потребовать много памяти
- **Время выполнения** — обработка может занять минуты для больших документов
- **Зависимости** — все шаги должны выполняться последовательно
- **Транзакционность** — нет полной транзакции на весь пайплайн (частичные результаты могут сохраняться)

### Использование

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
```

## Парсеры

### Базовый парсер

Все парсеры наследуются от `BaseParser` и реализуют метод `parse()`.

### FB2 парсер

Парсер для формата FictionBook 2.0 (`.fb2`).

**Особенности:**
- Извлечение метаданных (название, автор, серия)
- Рекурсивный парсинг секций с сохранением иерархии
- Извлечение текста с сохранением структуры

**Использование:**

```python
from src.kirana.processing.parsers.fb2_parser import Fb2Parser

parser = Fb2Parser()
units = await parser.parse(filepath="/path/to/book.fb2", context=context)
```

### Другие парсеры (в планах)

PDF, DOCX, HTML — см. [parsers/README.md](parsers/README.md#запланированные-парсеры).

## Чанкеры

### Стратегии

1. **RecursiveCharacter** — рекурсивное разбиение по символам (LangChain)
2. **TokenOverlap** — разбиение по токенам с перекрытием (LangChain)

### Использование

```python
from src.kirana.processing.steps.chunking_step import get_chunker_instance

chunker = get_chunker_instance(
    strategy_name="recursive_character",
    chunk_size=500,
    chunk_overlap=50
)

chunks = chunker.chunk_text(text)
```

## Векторизаторы

### EmbeddingModelVectorizer

Векторизатор на основе HuggingFace моделей.

**Поддерживаемые модели:**
- `sentence-transformers/all-MiniLM-L6-v2` (по умолчанию)
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (многоязычный)

**Использование:**

```python
from src.kirana.processing.vectorizers.embedding_model import EmbeddingModelVectorizer

vectorizer = EmbeddingModelVectorizer(
    model_name_or_path="sentence-transformers/all-MiniLM-L6-v2"
)

vector = await vectorizer.vectorize_text("Text to vectorize")
```

## Шаги пайплайна

Подробная документация по каждому шагу:
- [initialization_step.md](steps/initialization_step.md)
- [preprocessing_step.md](steps/preprocessing_step.md)
- [parsing_step.md](steps/parsing_step.md)
- [chunking_step.md](steps/chunking_step.md)
- [vectorization_step.md](steps/vectorization_step.md)
- [storage_step.md](steps/storage_step.md)
- [enrichment.md](steps/enrichment.md) ✅
- [raptor.md](steps/raptor.md) ✅

## Общие модели

### ProcessedDocContext

Контекст обработки документа, передаваемый между шагами.

**Поля:**
- `source_id` — ID исходного документа
- `filepath` — путь к файлу
- `processed_doc_id` — ID обработанного документа
- `detected_format` — определенный формат
- `extracted_metadata` — извлеченные метаданные
- `language` — определенный язык

### StructuredUnitInternal

Внутреннее представление структурной единицы.

**Поля:**
- `unit_type` — тип единицы
- `sequence_order` — порядок
- `title` — заголовок
- `text_content` — текст
- `vector` / `vector_model_name` — векторное представление (если включена векторизация юнитов)
- `level` — уровень вложенности
- `parent_internal_id` — ID родителя (временный)
- `db_id` — ID в БД (после сохранения)

### TextFragment

Внутреннее представление чанка текста.

**Поля:**
- `text` — текст чанка
- `parent_unit_db_id` — ID структурной единицы
- `sequence_order_in_unit` — порядок в единице
- `token_count` — количество токенов
- `vector` — векторное представление
- `entities` — именованные сущности (после обогащения)
- `summary` — резюме (после обогащения)
- `chunk_db_id` — ID в БД (после сохранения)

## Исключения

- `ProcessingError` — общая ошибка обработки
- `FileAccessError` — ошибка доступа к файлу
- `UnsupportedFormatError` — неподдерживаемый формат
- `ParsingError` — ошибка парсинга
- `VectorizationError` — ошибка векторизации
- `StorageError` — ошибка сохранения
- `EnrichmentError` — ошибка обогащения

## Тестирование

Тесты находятся в `tests/processing/`:
- `test_pipeline.py` — тесты пайплайна
- `parsers/` — тесты парсеров
- `chunkers/` — тесты чанкеров

### Интеграционные тесты

Часть тестов помечена маркером `integration` и требует запущенных сервисов (например PostgreSQL).
По умолчанию они **пропускаются**. Чтобы включить их, установите:

`RUN_INTEGRATION_TESTS=1`

### Предобработка файлов без расширения

Если файл не имеет расширения, шаг `preprocessing_step` пытается определить формат по сигнатуре:
- `%PDF` → `pdf`
- наличие `FictionBook` → `fb2`
- иначе → `txt`
- `steps/` — тесты шагов
- `vectorizers/` — тесты векторизаторов
