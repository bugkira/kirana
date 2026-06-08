# Руководство по тестированию проекта Kirana

## Быстрый старт

### Запуск всех тестов
```bash
cd src/kirana
pytest tests/
```

### Запуск только unit-тестов (быстрые, без сервисов)
```bash
pytest tests/ -m unit -v
```

### Запуск с покрытием кода
```bash
pytest tests/ --cov=kirana --cov-report=html --cov-report=term
```

### Запуск конкретного модуля
```bash
# API тесты
pytest tests/api/

# Processing тесты
pytest tests/processing/

# Core тесты
pytest tests/core/
```

### Интеграционные тесты и E2E (шпаргалка)

В репозитории два разных уровня «живых» проверок:

| Уровень | Что проверяет | Включение | Типичные зависимости |
|--------|----------------|-----------|----------------------|
| **Интеграция (pytest `-m integration`)** | Код тестов ходит в **реальные** Postgres / ES / Qdrant из фикстур, либо API с реальной БД в процессе pytest | `RUN_INTEGRATION_TESTS=1` | Postgres (часто `localhost:5433`), опционально ES, Qdrant |
| **MVP E2E (HTTP)** | Один процесс pytest дергает **уже поднятый** HTTP API как чёрный ящик: ingest → poll → RAG | `KIRANA_MVP_E2E=1` | Полный стек: API + **Celery worker**, Redis, RabbitMQ, Postgres, ES, Qdrant, LLM (как в `.env` API) |

Из **корня репозитория** (как в `pyproject.toml`, `testpaths = ["src/kirana/tests"]`):

```bash
# Все интеграционные тесты по маркеру (БД/сервисы должны быть доступны по URL из env)
RUN_INTEGRATION_TESTS=1 poetry run pytest src/kirana/tests -m integration -v --tb=short

# Только обработка + БД (пример узкой выборки)
RUN_INTEGRATION_TESTS=1 poetry run pytest src/kirana/tests/processing/steps/test_initialization_step.py -m integration -v

# Живой E2E: API уже слушает порт (с хоста при docker-compose часто 8002 → задайте базовый URL)
export KIRANA_MVP_E2E=1
export KIRANA_MVP_API_BASE=http://localhost:8002   # если в .env API_PORT=8002
poetry run pytest src/kirana/tests/integration/test_mvp_e2e_api.py -v

# E2E + проверки в PostgreSQL (и опционально ES/Qdrant) — тот же POSTGRES_URL, что видит pytest-хост
export KIRANA_MVP_E2E_OBSERVABLE=1
export POSTGRES_URL=postgresql+asyncpg://admin:admin@localhost:5433/db
poetry run pytest src/kirana/tests/integration/test_mvp_e2e_api.py -v -k observable
```

Дополнительно для observable-слоя см. таблицу переменных в разделе **MVP end-to-end** ниже (`KIRANA_MVP_E2E_CHECK_ES`, `KIRANA_MVP_QDRANT_URL` и т.д.).

## Типы тестов

### Unit-тесты (быстрые, изолированные)
- Используют моки для всех зависимостей
- Не требуют запущенных сервисов
- Маркированы `@pytest.mark.unit`

```bash
pytest tests/ -m unit
```

### Функциональные тесты
- Тестируют API endpoints
- Используют моки для внешних зависимостей
- Не требуют запущенных сервисов

```bash
pytest tests/api/ -m "not integration"
```

### Интеграционные тесты
- Требуют запущенные сервисы (PostgreSQL, Elasticsearch, Qdrant)
- Маркированы `@pytest.mark.integration`
- По умолчанию пропускаются

```bash
# Включить интеграционные тесты (из корня репозитория)
RUN_INTEGRATION_TESTS=1 poetry run pytest src/kirana/tests -m integration -v
```

**Важно:** тесты в `src/kirana/tests/database/elastic_search/` перед каждым тестом очищают индексы `chunks` и `summaries` (`delete_by_query`). Не направляйте `RUN_INTEGRATION_TESTS=1` на тот же экземпляр Elasticsearch, что использует рабочий docker-compose: данные в PostgreSQL и Qdrant сохранятся, а чанки в ES пропадут.

**Индекс `chunks`:** для новых окружений приложение создаёт индекс с явным маппингом (поля UUID — `keyword`). Старый индекс, созданный только с `entity_ids`, мог получить `source_id` как `text` с сабполем `.keyword`; запросы в коде учитывают оба варианта. Чтобы полностью перейти на явный маппинг в dev, удалите индекс `chunks` (или весь том ES) и заново обработайте документы.

### MVP end-to-end (живой API + опционально БД/индексы)

Файл: `src/kirana/tests/integration/test_mvp_e2e_api.py`. Нужны запущенные API, Celery worker, PostgreSQL, Redis, RabbitMQ, Elasticsearch, Qdrant и доступный LLM (как у API).

**Только HTTP** (process → poll → RAG):

```bash
cd /path/to/repo
KIRANA_MVP_E2E=1 poetry run pytest src/kirana/tests/integration/test_mvp_e2e_api.py -v
```

**Наблюдаемый e2e**: те же шаги плюс проверки PostgreSQL (asyncpg, тот же `POSTGRES_URL`, что у приложения), согласованность chunk/unit; опционально Elasticsearch и Qdrant.

```bash
KIRANA_MVP_E2E=1 KIRANA_MVP_E2E_OBSERVABLE=1 poetry run pytest src/kirana/tests/integration/test_mvp_e2e_api.py -v -k observable
```

Переменные:

| Переменная | Назначение |
|------------|------------|
| `KIRANA_MVP_API_BASE` | URL API (по умолчанию `http://localhost:8000`) |
| `KIRANA_MVP_FB2_PATH` | Путь к `.fb2` для API и worker |
| `KIRANA_MVP_TIMEOUT` / `KIRANA_MVP_POLL` | Таймаут и интервал опроса статуса |
| `POSTGRES_URL` | Для observable-слоя (asyncpg; при необходимости замените `+asyncpg` на `postgresql://` в коде уже учтено) |
| `KIRANA_MVP_E2E_CHECK_ES=1` | Проверить индекс ES `chunks` по `source_id` |
| `KIRANA_MVP_E2E_CHECK_QDRANT=1` | Проверить Qdrant `points/count` по payload `source_id` |
| `KIRANA_MVP_QDRANT_URL` | Базовый URL REST Qdrant, если не совпадает с настройками |

Вспомогательная логика: `src/kirana/tests/integration/_mvp_e2e_helpers.py`.

## Структура тестов

### API тесты (`tests/api/`)

**Модульные тесты (с моками):**
- `test_documents_extended.py` - расширенные тесты документов
- `test_rag_extended.py` - расширенные тесты RAG
- `test_search_extended.py` - расширенные тесты поиска
- `test_summaries_extended.py` - расширенные тесты резюме

**Функциональные тесты:**
- `test_health.py` - health checks
- `test_documents.py` - обработка документов
- `test_rag.py` - RAG запросы
- `test_search.py` - поиск
- `test_summaries.py` - резюме

### Processing тесты (`tests/processing/`)

- `parsers/` - тесты парсеров (FB2)
- `chunkers/` - тесты чанкеров
- `vectorizers/` - тесты векторизаторов
- `steps/` - тесты шагов пайплайна
- `test_pipeline.py` - тесты пайплайна

### Database тесты (`tests/database/`)

**Требуют запущенные сервисы:**
- `postgresql/` - тесты PostgreSQL репозиториев
- `elastic_search/` - тесты Elasticsearch клиента
- `qdrant/` - тесты Qdrant клиента

### Core тесты (`tests/core/`)

- `test_retry.py` - тесты retry логики

## Фикстуры

Все тесты используют общие фикстуры:

**API тесты (`tests/api/conftest.py`):**
- `async_client` - AsyncClient для async тестов
- `sync_client` - TestClient для sync тестов
- `mock_es_client_async` - мок Elasticsearch
- `mock_qdrant_client_async` - мок Qdrant
- `mock_*_repo` - моки репозиториев БД
- `sample_***` - тестовые данные

**Processing тесты (`tests/processing/conftest.py`):**
- `mock_tokenizer` - мок токенизатора
- `mock_vectorizer` - мок векторизатора
- `base_doc_context` - базовый контекст документа

## Примеры

### Unit-тест с моками

```python
@pytest.mark.unit
async def test_search_with_mocks(async_client, mock_es_client_async):
    """Пример unit-теста с моками."""
    mock_es_client_async.search_chunks = AsyncMock(return_value=[])

    with patch("kirana.api.main.get_es_client", return_value=mock_es_client_async):
        response = await async_client.post("/api/v1/search", json={"query": "test"})
        assert response.status_code == 200
        assert response.json() == {"results": []}
```

### Интеграционный тест

```python
@pytest.mark.integration
async def test_database_connection(db_session):
    """Пример integration-теста с реальной БД."""
    # Требует RUN_INTEGRATION_TESTS=1
    result = await db_session.execute(select(1))
    assert result.scalar() == 1
```

## Маркеры тестов

- `@pytest.mark.unit` - unit-тесты (быстрые, с моками)
- `@pytest.mark.integration` - integration-тесты (требуют сервисы)
- `@pytest.mark.slow` - медленные тесты
- `@pytest.mark.asyncio` - асинхронные тесты (автоматически для async функций)

## Покрытие тестами

### Текущее покрытие

- ✅ API endpoints - основные сценарии покрыты
- ✅ Processing pipeline - основные компоненты покрыты
- ✅ Core модули (retry, logging) - полное покрытие
- ⚠️ Database тесты - требуют запущенные сервисы

### Генерация отчета покрытия

```bash
# HTML отчет
pytest tests/ --cov=kirana --cov-report=html
open htmlcov/index.html

# Терминальный отчет
pytest tests/ --cov=kirana --cov-report=term-missing
```

## Отладка тестов

### Запуск с подробным выводом
```bash
pytest tests/api/test_health.py -v -s
```

### Запуск конкретного теста
```bash
pytest tests/api/test_health.py::test_health_check -v
```

### Запуск с отладчиком
```bash
pytest tests/api/test_health.py --pdb
```

### Запуск с фильтрацией
```bash
# Только unit-тесты
pytest tests/ -m unit

# Только API тесты
pytest tests/api/

# Пропустить медленные тесты
pytest tests/ -m "not slow"
```

## Best Practices

1. **Используйте моки для unit-тестов** - не требуйте запущенных сервисов
2. **Тестируйте граничные случаи** - пустые результаты, ошибки, невалидные данные
3. **Проверяйте структуру ответов** - не только статус код
4. **Используйте фикстуры** - переиспользуйте тестовые данные
5. **Маркируйте тесты** - unit/integration/slow для удобной фильтрации
6. **Изолируйте тесты** - каждый тест должен быть независимым

## Troubleshooting

### Проблема: Тесты падают с ошибкой подключения
**Решение**:
- Используйте моки для unit-тестов
- Или запустите сервисы через docker-compose для integration тестов

### Проблема: Тесты медленные
**Решение**:
- Запускайте только unit-тесты: `pytest -m unit`
- Используйте маркер `@pytest.mark.slow` для медленных тестов

### Проблема: Integration тесты не запускаются
**Решение**:
- Установите переменную окружения: `RUN_INTEGRATION_TESTS=1`
- Убедитесь, что сервисы запущены: `docker-compose up -d`

### Проблема: Конфликты с глобальными переменными
**Решение**:
- Используйте фикстуры с правильным scope и cleanup
- Изолируйте тесты друг от друга

## Текущее состояние (после приведения контрактов)

- **Запуск без интеграции**: `poetry run pytest src/kirana/tests/ -m "not integration"` — проходит большая часть тестов.
- **Исправлено**: фикстура `async_session` (алиас `db_session`) в API; мок конфига RAG в тестах chain (`rag_use_request_cleaning`, `rag_cleaning_*`); тесты задачи `process_document_task` (патч менеджера сессий, порядок `run_until_complete.side_effect`); тесты поиска сущностей помечены `@pytest.mark.integration` и требуют БД с таблицами.
- **Исправлено**: тесты `test_coreference_step.py` приведены к контракту `resolve_coreferences(..., fragments, context, llm) -> DocumentEntityRegistry | None` (ожидание `None` при пустых фрагментах/без LLM/без processed_doc_id; патч `kirana.processing.common.llm_utils.invoke_llm` для fallback; фрагмент с «Он» для теста связывания).

## Дополнительная информация

Маркеры pytest, фикстуры и типичные сбои — в разделах выше; интеграционные тесты требуют поднятого стенда (см. `docs/infra/README.md`).
