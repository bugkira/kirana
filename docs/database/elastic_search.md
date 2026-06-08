# Elasticsearch модуль

Клиент для работы с Elasticsearch: полнотекстовый поиск и индексация.

## Обзор

Elasticsearch используется для:
- Полнотекстового поиска по чанкам
- Индексации резюме для поиска

## Структура

```
elastic_search/
├── client.py    # ElasticsearchClient
└── models.py    # Pydantic модели для ES
```

## Клиент

### ElasticsearchClient

Асинхронный клиент для работы с Elasticsearch.

**Методы:**
- `ping()` — проверка доступности
- `index_chunk()` — индексация чанка
- `get_chunk_text()` — получение текста чанка
- `search_chunks()` — поиск по чанкам
- `index_summary()` — индексация резюме
- `get_summary()` — получение резюме

## Индексы

### chunks

Индекс для чанков текста.

**Mapping:**
- `chunk_id` (keyword)
- `processed_doc_id` (keyword)
- `unit_id` (keyword)
- `chunk_text` (text, analyzer: standard)
- `chunking_method` (keyword)

### summaries

Индекс для резюме.

**Mapping:**
- `summary_id` (keyword)
- `summarized_object_id` (keyword)
- `summarized_object_type` (keyword)
- `summary_text` (text, analyzer: standard)
- `summary_model_name` (keyword)

## Модели

### ChunkDocES

Pydantic модель для документа чанка в ES.

### SummaryDocES

Pydantic модель для документа резюме в ES.

## Retry логика

Все операции обернуты в `@retry_elasticsearch` для автоматических повторов при сбоях.

## Тестирование

Тесты находятся в `tests/database/elastic_search/`.
