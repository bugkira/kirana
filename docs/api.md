# API модуль

FastAPI приложение для взаимодействия с системой Kirana.

## Обзор

API модуль предоставляет REST API endpoints для:
- Обработки документов
- Поиска по документам
- RAG запросов
- Мониторинга здоровья системы
- Метрик Prometheus

## Архитектурные решения

### Почему FastAPI?

Выбран FastAPI вместо альтернатив:
- **Flask** — синхронный по умолчанию, требует дополнительных библиотек для async
- **Django REST Framework** — избыточен для нашего случая, тяжелее
- **FastAPI** — нативный async/await, автоматическая документация (OpenAPI), высокая производительность, встроенная валидация через Pydantic

### Архитектура приложения

Приложение построено на принципах:
1. **Dependency Injection** — зависимости (репозитории, клиенты) инжектируются через FastAPI Depends
2. **Разделение ответственности** — роутеры разделены по функциональности (health, metrics, документы)
3. **Middleware для cross-cutting concerns** — метрики и логирование через middleware
4. **Lifespan events** — инициализация и cleanup ресурсов при старте/остановке

### Структура роутеров

- **`main.py`** — основное приложение, главные роутеры (документы, поиск, RAG)
- **`health.py`** — health checks (liveness, readiness)
- **`metrics.py`** — Prometheus метрики endpoint

Такое разделение позволяет:
- Изолировать функциональность
- Легко тестировать отдельные части
- Переиспользовать роутеры в других приложениях

## Структура

```
api/
├── main.py          # FastAPI приложение и роутеры
├── schemas.py       # Pydantic схемы для валидации
├── health.py        # Health check endpoints
└── metrics.py       # Prometheus metrics endpoint
```

## Endpoints

### Документы

- `POST /api/v1/documents/process` — Обработать документ
- `GET /api/v1/documents/{source_id}/status` — Статус обработки документа; в ответе помимо `status` и `error_message` могут быть `pipeline_stage`, `indexing_status`, `indexing_error`, `indexing_updated_at` (для UI и отладки длительного пайплайна и сбоев Elasticsearch/Qdrant)
- `GET /api/v1/documents` — Список документов

### Поиск

- `POST /api/v1/search` — Поиск по документам (гибридный: векторный + текстовый)

### RAG

- `POST /api/v1/rag/query` — RAG запрос с генерацией ответа

### Research (read-only)

- `POST /api/v1/research/chunks-by-entities` — чанки документа по каноническим сущностям (`entity_id` в `named_entity_mentions`); тело: `processed_doc_id`, `entity_ids` (≥1 UUID) или `canonical_names` (≥1 строка), `entity_match`: `"any"` (хотя бы одна сущность в чанке) или `"all"` (все в одном чанке, по умолчанию), опционально `max_chunks` (1–200). Ответ: `chunk_ids`, `resolved_entity_ids`, `truncated`.
- `POST /api/v1/research/chunk-texts` — тексты чанков из Elasticsearch для чанков, принадлежащих `processed_doc_id`; до 32 `chunk_id` за запрос, опционально `max_chars_per_chunk`.

Пример (все перечисленные персонажи в одном чанке — `entity_match: "all"`):

```bash
curl -sS -X POST "http://127.0.0.1:8000/api/v1/research/chunks-by-entities" \
  -H "Content-Type: application/json" \
  -d '{"processed_doc_id":"<uuid>","entity_ids":["<e1>","<e2>"],"entity_match":"all","max_chunks":50}'
```

### Мониторинг

- `GET /health` — Health check (liveness probe)
- `GET /health/ready` — Readiness probe
- `GET /metrics` — Prometheus metrics

### Документация

- `GET /documentation` — Страница с документацией (HTML)
  - Ссылка на Swagger API Docs (`/docs`)
  - Ссылка на MkDocs документацию (настраивается через `MKDOCS_URL`)
- `GET /docs` — Swagger UI (автогенерируемая документация API)

## Примеры использования

### Обработка документа

```python
POST /api/v1/documents/process
{
    "filepath": "/path/to/book.fb2",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "chunker_strategy": "recursive_character"
}
```

### Поиск

```python
POST /api/v1/search
{
    "query": "главный герой",
    "limit": 10
}
```

### RAG запрос

`POST /api/v1/rag/query` выполняет гибридный поиск (Qdrant + Elasticsearch) и генерирует ответ с помощью LLM.

Параметры запроса:
- `query` (или `messages`) — вопрос или диалог в формате OpenAI.
- `top_k` — количество фрагментов документов в контексте (по умолчанию 5).
- `filter_metadata` — фильтр по метаданным, например `{"source_id": "<uuid>"}` для ограничения поиска одним документом.
- `source_ids` — список UUID документов для поиска по нескольким произведениям (цикл/серия); при наличии объединяется с `filter_metadata`.

Поиск ограничивается указанными документами: векторный поиск (Qdrant) и полнотекстовый (Elasticsearch) учитывают `source_id`/`source_ids`.

```python
POST /api/v1/rag/query
{
    "query": "О чем эта книга?",
    "top_k": 5,
    "filter_metadata": {"source_id": "123e4567-e89b-12d3-a456-426614174000"}
}
```

### Ответ `RAGQueryResponse`

Помимо `answer`, `sources`, `query` в ответе могут быть поля для **контроля качества** и отладки:

| Поле | Назначение |
|------|------------|
| **`status`** | Итоговый статус после валидации (и при необходимости self-refine): `ok`, `format_error`, `logic_error`, `context_insufficient`. Вычисляется детерминированно из `validation_report` и канонических фраз «нет ответа в контексте». См. `docs/rag/generation.md` §8. |
| **`validation_report`** | Подробности проверок ссылок `[1]..[N]`, цитат `«…»`, опционально NLI (связность). |
| **`validation_warning`** | Краткое предупреждение для UI, если ответ прошёл с рисками. |
| **`chunks_used`** | Нормализованный список фрагментов, на которые опирался ответ (в т.ч. для трассировки `context_tier` в метаданных). |

Режим **deep research** (если включён в запросе) обрабатывается оркестратором в `src/kirana/assistant/deep_research/`; описание поведения — в [rag/deep_research.md](rag/deep_research.md).

## Зависимости

- FastAPI
- Pydantic для валидации
- Prometheus client для метрик
- Структурированное логирование (structlog)

## Конфигурация

Настройки API находятся в `config/settings.py`:
- `API_HOST`
- `API_PORT`
- `API_WORKERS`

## Middleware

Middleware применяется в порядке регистрации (сверху вниз):

1. **MetricsMiddleware** — сбор метрик запросов (количество, длительность)
   - Собирает метрики до и после обработки запроса
   - Интегрирован с Prometheus
   - Не блокирует запросы при ошибках сбора метрик

2. **LoggingMiddleware** — структурированное логирование запросов
   - Логирует все входящие запросы
   - Добавляет контекст (method, path, status_code, duration)
   - Использует structlog для структурированных логов

### Почему middleware, а не декораторы?

Middleware подходит для cross-cutting concerns (метрики, логирование), которые нужны для всех endpoints. Декораторы пришлось бы добавлять к каждому endpoint вручную.

## Lifespan Events

FastAPI lifespan events используются для:
- **Инициализация при старте:**
  - Настройка логирования
  - Инициализация Redis кэша
  - Инициализация клиентов БД (ES, Qdrant)
  - Запуск сервера метрик
  - Инициализация векторизатора (если нужен)

- **Cleanup при остановке:**
  - Закрытие соединений с БД
  - Закрытие Redis кэша
  - Закрытие клиентов ES и Qdrant

Это гарантирует правильное управление ресурсами и предотвращает утечки соединений.

## Обработка ошибок

### Exception Handlers

Приложение использует глобальные exception handlers для единообразной обработки ошибок:

- **`ProcessingError`** — ошибки обработки документов (400 Bad Request)
- **`DatabaseError`** — ошибки БД (500 Internal Server Error)
- **`HTTPException`** — стандартные HTTP ошибки FastAPI
- **`Exception`** — неожиданные ошибки (500 Internal Server Error)

Все ошибки возвращаются в формате:
```json
{
    "error": "Error message",
    "detail": "Additional details"
}
```

### Почему централизованная обработка?

Централизованные exception handlers позволяют:
- Единообразно обрабатывать ошибки во всем приложении
- Логировать все ошибки в одном месте
- Не дублировать код обработки ошибок в каждом endpoint
- Легко изменять формат ответов при ошибках

## Health Checks (`health.py`)

### Зачем нужны health checks?

Health checks используются:
- **Kubernetes** — для определения, когда перезапускать под (liveness) и когда отправлять трафик (readiness)
- **Load balancers** — для исключения нездоровых инстансов из балансировки
- **Мониторинг** — для отслеживания доступности сервисов

### Endpoints

1. **`GET /health`** (liveness probe)
   - Проверяет, что приложение работает
   - Всегда возвращает 200 OK, если API доступен
   - Используется Kubernetes для определения, нужно ли перезапускать под

2. **`GET /health/ready`** (readiness probe)
   - Проверяет готовность всех зависимостей (PostgreSQL, Elasticsearch, Qdrant, Celery)
   - Возвращает 200 OK если все готовы, 503 если что-то недоступно
   - Используется Kubernetes для определения, готов ли под принимать трафик

3. **`GET /health/live`** (альтернативный liveness)
   - Аналогичен `/health`, но с явным названием

### Circuit Breaker в health checks

Health checks используют Circuit Breaker для каждого сервиса:
- Предотвращает лишние запросы к неработающим сервисам
- Автоматически восстанавливается при восстановлении сервиса
- Логирует переходы состояний для мониторинга

### Конфигурация Circuit Breakers

- **PostgreSQL, Elasticsearch, Qdrant**: `failure_threshold=3`, `recovery_timeout=30s`
- **Celery**: `failure_threshold=2`, `recovery_timeout=60s` (более строгий, т.к. критичен для обработки)

## Schemas (`schemas.py`)

### Зачем Pydantic для валидации?

Pydantic используется для валидации запросов и ответов:
- **Автоматическая валидация** — типы проверяются автоматически
- **Валидация бизнес-логики** — кастомные валидаторы для сложных случаев
- **Автоматическая документация** — схемы используются для генерации OpenAPI
- **Безопасность** — защита от невалидных данных на входе

### Типы схем

1. **Request schemas** — валидация входящих данных
   - `ProcessDocumentRequest` — обработка документа
   - `SearchRequest` — поиск
   - `RAGQueryRequest` — RAG запросы

2. **Response schemas** — структура ответов
   - `ProcessDocumentResponse` — результат обработки
   - `SearchResponse` — результаты поиска
   - `RAGQueryResponse` — ответ RAG

### Кастомные валидаторы

В схемах используются кастомные валидаторы:
- **`validate_filepath`** — проверка существования файла, размера
- **`validate_chunk_params`** — проверка логики параметров чанкинга (overlap < size)

### Версионирование API

API версионируется через префикс `/api/v1/`. Это позволяет:
- Изменять API без breaking changes для существующих клиентов
- Поддерживать несколько версий одновременно
- Плавно мигрировать клиентов на новые версии

## Rate Limiting

### Обзор

API использует `slowapi` для rate limiting:
- Защита от злоупотреблений
- Ограничение нагрузки на систему
- Настраиваемые лимиты по endpoints

### Конфигурация

- **По умолчанию**: 60 запросов в минуту
- **Хранение счетчиков**: Redis (для распределенных систем)
- **Идентификация**: по IP адресу (`get_remote_address`)

### Когда rate limiting важен

- Production окружения — защита от DDoS
- Публичные API — ограничение использования
- Ресурсоемкие операции — защита от перегрузки

## Тестирование

Тесты находятся в `tests/api/`:
- `test_health.py` — тесты health checks
- `test_documents.py` — тесты обработки документов
- `test_search.py` — тесты поиска
- `test_rag.py` — тесты RAG
