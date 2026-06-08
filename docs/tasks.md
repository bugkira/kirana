# Tasks модуль

Асинхронная обработка документов через Celery.

## Структура

```
tasks/
├── app.py                    # Celery приложение
└── document_processing.py    # Задача обработки документов
```

## Зависимости

Модуль требует следующие сервисы:

- **RabbitMQ** — брокер сообщений для Celery (настраивается через `CELERY_BROKER_URL`)
- **Redis** — backend для результатов задач (настраивается через `CELERY_RESULT_BACKEND`)
- **PostgreSQL** — база данных для хранения метаданных документов
- **Elasticsearch** — для полнотекстового поиска (опционально с аутентификацией)
- **Qdrant** — векторная база данных (опционально с API key)

**Примечание**: Redis используется и для кэширования (через `core.cache`), и для Celery backend.

## Celery приложение

### Конфигурация

Celery приложение настроено в `app.py`:

```python
from src.kirana.tasks.app import celery_app

# Использование
celery_app.send_task('kirana.process_document', args=[...])
```

### Настройки

- **Broker**: RabbitMQ (из `CELERY_BROKER_URL`, по умолчанию `amqp://guest:guest@localhost:5672//`)  <!-- pragma: allowlist secret -->
- **Backend**: Redis (из `CELERY_RESULT_BACKEND`, по умолчанию `redis://localhost:6379/0`)
- **Task serialization**: JSON
- **Result serialization**: JSON
- **Task time limit**: 3600 секунд (1 час)
- **Task soft time limit**: 3300 секунд (55 минут)
- **Worker max tasks per child**: 50 (перезапуск воркера после 50 задач)
- **Result expires**: 3600 секунд (1 час)

## Задачи

### process_document_task

Асинхронная обработка документа.

**Параметры:**
- `filepath` (str) — путь к файлу
- `source_id` (UUID, optional) — ID исходного документа (если уже создан)
- `chunk_size` (int, optional) — размер чанка
- `chunk_overlap` (int, optional) — перекрытие чанков
- `chunker_strategy` (str, optional) — стратегия чанкинга
- `embedding_model` (str, optional) — модель векторизации
- `qdrant_collection_name` (str, optional) — имя коллекции Qdrant

**Возвращает:**
```python
{
    "source_id": "uuid",
    "status": "completed" | "failed",
    "error": "error message" | None
}
```

**Особенности:**
- Использует `structlog` для логирования
- Инициализирует `ElasticsearchClient` с поддержкой аутентификации (API key, username/password, SSL)
- Использует `SecretStr` для безопасной передачи API ключей в LLM
- Правильно закрывает event loop и соединения при ошибках
- Обрабатывает различные типы ошибок (ProcessingError, ConnectionError, TimeoutError и т.д.)

**Использование:**

```python
from src.kirana.tasks.document_processing import process_document_task

# Синхронный вызов (для тестирования)
result = process_document_task(
    filepath="/path/to/book.fb2",
    chunk_size=500,
    chunk_overlap=50
)

# Асинхронный вызов через Celery
task = process_document_task.delay(
    filepath="/path/to/book.fb2",
    chunk_size=500,
    chunk_overlap=50
)

# Получение результата
result = task.get(timeout=300)  # timeout в секундах
```

## Запуск воркеров

### Локально

```bash
celery -A src.kirana.tasks.app worker --loglevel=info
```

### С Docker

```yaml
celery_worker:
  build: .
  command: celery -A src.kirana.tasks.app worker --loglevel=info
  depends_on:
    - rabbitmq
    - redis
```

## Мониторинг

### Flower

Flower — веб-интерфейс для мониторинга Celery:

```bash
pip install flower
celery -A src.kirana.tasks.app flower
```

Доступен по адресу: `http://localhost:5555`

### Метрики

Метрики Celery интегрированы с Prometheus через `prometheus-celery-exporter`.

## Обработка ошибок

Задачи автоматически обрабатывают ошибки:

- **ProcessingError** — бизнес-логика ошибки, не требует retry, возвращает `{"status": "failed", "error": "..."}`
- **ValueError, TypeError, AttributeError, ConnectionError, TimeoutError** — известные ошибки, не требуют retry
- **Exception** (прочие) — неожиданные ошибки, требуют retry (до 3 попыток с задержкой 60 секунд)

При любой ошибке:
- Логирование через `structlog` с полным traceback
- Правильное закрытие event loop и соединений (Qdrant, Elasticsearch)
- Возврат структурированного ответа с информацией об ошибке

## Retry логика

Задачи используют встроенную retry логику Celery:
- Максимум 3 попытки (`max_retries=3`)
- Задержка между попытками: 60 секунд (`default_retry_delay=60`)
- Retry применяется только к неожиданным ошибкам (не к ProcessingError)

## Логирование

Модуль использует `structlog` для структурированного логирования:
- Все логи форматируются через `structlog.get_logger(__name__)`
- Логирование ошибок через `logger.exception()` с полным traceback
- Логирование предупреждений через `logger.warning()`

## Тестирование

Тесты задач находятся в `tests/tasks/`:

```bash
pytest tests/tasks/ -v
```

Тесты покрывают:
- Ленивую инициализацию `DatabaseTask.db_session_manager`
- Успешную обработку документа
- Обработку `ProcessingError` (без retry)
- Обработку неожиданных ошибок (с retry)
- Правильное закрытие соединений при ошибках
