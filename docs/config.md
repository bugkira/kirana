# Конфигурация

Централизованная конфигурация приложения с использованием Pydantic Settings.

## Обзор

Модуль `config` предоставляет единую точку конфигурации для всех компонентов системы через переменные окружения и файлы конфигурации.

## Архитектурные решения

### Почему Pydantic Settings?

Выбран Pydantic Settings вместо альтернатив:
- **python-dotenv** — только загрузка из .env, нет валидации и типизации
- **configparser** — устаревший подход, нет валидации типов
- **dynaconf** — сложнее, избыточно для наших задач
- **Pydantic Settings** — валидация типов, поддержка .env, переменных окружения, встроенная типизация

### Преимущества подхода

1. **Валидация на старте** — все настройки проверяются при загрузке, ошибки обнаруживаются сразу
2. **Типизация** — IDE подсказки и проверка типов на этапе разработки
3. **Единая точка конфигурации** — все настройки в одном месте
4. **Гибкость** — поддержка разных источников (env, .env, defaults)

### Иерархия загрузки настроек

Настройки загружаются в следующем порядке (приоритет снизу вверх):
1. Значения по умолчанию в классе `Settings`
2. Файл `.env` (если существует)
3. Переменные окружения
4. Вложенные настройки через `__` (например, `DATABASE__HOST`)

Это позволяет:
- Иметь безопасные значения по умолчанию для разработки
- Переопределять через `.env` для локальной разработки
- Использовать переменные окружения в production (Docker, Kubernetes)

## Структура

```
config/
└── settings.py    # Pydantic Settings класс
```

## Основные настройки

### Базы данных

- **PostgreSQL**: `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`
- **Elasticsearch**: `ELASTICSEARCH_HOSTS` (список хостов)
- **Qdrant**: `QDRANT_HOST`, `QDRANT_PORT`
- **Redis**: `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB`

### API

- `API_HOST` — хост API сервера (по умолчанию: `0.0.0.0`)
- `API_PORT` — порт API сервера (по умолчанию: `8000`)
- `API_WORKERS` — количество воркеров (по умолчанию: `1`)
- `MKDOCS_URL` — URL для MkDocs документации (по умолчанию: `http://localhost:8000/docs/mkdocs`)
  - Используется на странице `/documentation` для ссылки на MkDocs
  - Может указывать на GitHub Pages, отдельный сервер или локальный адрес

### LLM

- `LLM_PROVIDER` — провайдер LLM (`openai` или `ollama`)
- `OPENAI_API_KEY` — API ключ OpenAI
- `OLLAMA_BASE_URL` — URL Ollama сервера
- `OLLAMA_MODEL` — модель Ollama

### Celery

- `CELERY_BROKER_URL` — URL брокера (RabbitMQ)
- `CELERY_RESULT_BACKEND` — URL бэкенда результатов

### Обработка

- `CHUNKER_STRATEGY` — стратегия чанкинга (`recursive_character` или `token_overlap`)
- `CHUNK_SIZE` — размер чанка
- `CHUNK_OVERLAP` — перекрытие чанков
- `VECTORIZER_MODEL` — модель векторизации

### RAG

Основные переменные (класс `Settings` в `src/kirana/config/settings.py`; в env — префикс как у остальных полей, например `RAG_TOP_K_VECTOR`):

**Поиск и контекст**

- `rag_top_k_vector`, `rag_top_k_text` — лимиты каналов Qdrant и Elasticsearch
- `rag_enable_reranker`, `rag_reranker_model`, `rag_top_k_candidates` — reranker после RRF
- `rag_enable_query_fanout`, `rag_num_paraphrases`, `rag_enable_hyde` — дополнительные проекции запроса для retrieval
- `rag_add_neighbor_chunks`, `rag_neighbor_chunks_per_side`, `rag_max_context_tokens` — соседние чанки (context expander)
- `rag_use_hierarchical_context`, `rag_hierarchical_context_max_chars` — иерархический Markdown-контекст (документ / раздел / фрагменты)

**Опциональные компоненты RAG** (включаются флагами; при `None` / `False` шаг пропускается):

| Настройка | Поведение при выключении |
|-----------|--------------------------|
| `rag_enable_reranker` | ранжирование только по скору RRF |
| `rag_validate_consistency` | без NLI-проверки противоречий |
| `rag_extractor_llm` | claims не извлекаются (`[]`) |
| `rag_use_request_cleaning` | запрос идёт в retrieval без cleaning/chit-chat ветки |

**Постобработка ответа**

- `rag_validate_citations`, `rag_validate_quotes`, `rag_quote_similarity_threshold`
- `rag_validate_consistency`, `rag_nli_model_name`, `rag_nli_entailment_threshold`, `rag_nli_device`
- `rag_enable_self_refine`, `rag_max_refine_attempts`
- `rag_validation_report_in_response` — отдавать отчёт валидации в API

**Очистка запроса (request cleaning)**

- `rag_use_request_cleaning` — включить детерминированную гигиену + LLM-экстрактор (факты, вопросы, chit-chat)
- `rag_cleaning_dialog_window` — число последних сообщений диалога для экстрактора
- `rag_cleaning_max_consecutive_newlines` — схлопывание переносов строк

Поведение cleaning и расширения контекста описаны в `docs/rag/augmented.md`.

### Логирование

- `LOG_LEVEL` — уровень логирования (`DEBUG`, `INFO`, `WARNING`, `ERROR`)
- `LOG_FORMAT` — формат логов (`json` или `text`)

## Использование

```python
from src.kirana.config import settings

# Доступ к настройкам
db_url = settings.postgres_url
es_hosts = settings.elasticsearch_hosts
```

## Переменные окружения

Все настройки могут быть переопределены через переменные окружения:

```bash
export POSTGRES_HOST=localhost
export POSTGRES_PORT=5432
export LOG_LEVEL=DEBUG
```

## Файл .env

Можно использовать файл `.env` в корне проекта:

```env
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=kirana
POSTGRES_USER=kirana
POSTGRES_PASSWORD=secret

ELASTICSEARCH_HOSTS=["http://localhost:9200"]
QDRANT_HOST=localhost
QDRANT_PORT=6333

REDIS_HOST=localhost
REDIS_PORT=6379
```

## Валидация

Pydantic автоматически валидирует все настройки при загрузке, что гарантирует корректность конфигурации.

### Кастомные валидаторы

В модуле используются кастомные валидаторы для сложных случаев:

- **`elasticsearch_hosts`** — парсит строку, JSON-массив или список
- **`llm_max_tokens`** — обрабатывает пустые строки как None

Это позволяет гибко настраивать систему через переменные окружения.

## Безопасность

### Секреты

⚠️ **Важно**: Никогда не коммитьте файлы `.env` с реальными паролями и ключами в репозиторий!

### Рекомендации для production

1. **Используйте переменные окружения** — не храните секреты в файлах
2. **Используйте секреты Kubernetes/Docker** — для управления секретами в production
3. **Ротация ключей** — периодически меняйте API ключи и пароли
4. **Разные ключи для разных окружений** — dev, staging, production должны иметь разные ключи

### Критичные настройки для production

- `POSTGRES_PASSWORD` — пароль БД
- `OPENAI_API_KEY` / `ELASTICSEARCH_API_KEY` / `QDRANT_API_KEY` — API ключи
- `SENTRY_DSN` — для мониторинга ошибок

### Настройки по окружениям

Система поддерживает разные окружения через переменные окружения:
- **Development** — локальная разработка (`.env` файл)
- **Staging** — тестовое окружение (переменные окружения)
- **Production** — production (секреты из Kubernetes/Docker)

## Ограничения

- Все настройки загружаются при старте приложения — изменения требуют перезапуска
- Нет динамической перезагрузки конфигурации (можно добавить при необходимости)
- Вложенные настройки через `__` могут быть неудобны для некоторых случаев
