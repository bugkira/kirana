# Database модуль

Работа с базами данных: PostgreSQL, Elasticsearch, Qdrant.

## Структура

```
database/
├── postgres/          # PostgreSQL модели и репозитории
│   ├── models.py      # SQLAlchemy ORM модели
│   ├── repositories.py # Репозитории для работы с данными
│   └── session.py     # Управление сессиями
├── elastic_search/    # Elasticsearch клиент
│   ├── client.py      # Elasticsearch клиент
│   └── models.py      # Pydantic модели для ES
├── qdrant/            # Qdrant векторная БД
│   ├── client.py      # Qdrant клиент
│   └── models.py      # Pydantic модели для Qdrant
├── schemas.py         # Pydantic схемы для валидации
└── exceptions.py      # Исключения БД
```

## PostgreSQL

### Модели

Основные модели данных:
- `SourceDocument` — исходные документы
- `ProcessedDocument` — обработанные документы
- `StructuralUnit` — структурные единицы (иерархия)
- `Chunk` — чанки текста
- `NamedEntityMention` — именованные сущности
- `InternalLink` — внутренние ссылки между чанками

### Репозитории

- `SourceDocumentRepository` — работа с исходными документами
- `ProcessedDocumentRepository` — работа с обработанными документами
- `StructuralUnitRepository` — работа со структурными единицами
- `ChunkRepository` — работа с чанками
- `NamedEntityMentionRepository` — работа с NER-упоминаниями
- `InternalLinkRepository` — работа с внутренними ссылками

Поддерживаемые операции (помимо create/get/list-методов):
- `ProcessedDocumentRepository.update()`, `ProcessedDocumentRepository.delete()`
- `StructuralUnitRepository.update()`, `StructuralUnitRepository.delete()`, `StructuralUnitRepository.get_hierarchy()`
- `ChunkRepository.update()`, `ChunkRepository.delete()`
- `NamedEntityMentionRepository.delete()`
- `InternalLinkRepository.delete()`

### Сессии

Асинхронные сессии SQLAlchemy с использованием `asyncpg`.

## Elasticsearch

### Клиент

`ElasticsearchClient` предоставляет методы для:
- Индексации чанков (`index_chunk`)
- Поиска по чанкам (`search_chunks`)
- Индексации резюме (`index_summary`)
- Получения резюме (`get_summary`)
- Работа со структурными юнитами (если используется индекс `structural_units_text`):
  - `index_structural_unit`, `get_structural_unit`, `delete_structural_unit`, `search_structural_units`

Аутентификация (опционально) поддерживается параметрами клиента:
- **API key**: `api_key=...`
- **Basic auth**: `username=...`, `password=...`
- **TLS**: `verify_certs=...`, `ca_certs=...`

### Индексы

- `chunks` — индекс для чанков текста
- `summaries` — индекс для резюме
- `structural_units_text` — (опционально) индекс для текста структурных единиц

### Модели

- `ChunkDocES` — модель документа чанка в ES
- `SummaryDocES` — модель документа резюме в ES

## Qdrant

### Клиент

`VectorDBClient` предоставляет методы для:
- Создания коллекций (`create_collection`)
- Вставки векторов (`upsert_points`)
- Поиска векторов (`search_vectors`)
- Удаления точек (`delete_points`)

### Payload

Каждая точка содержит payload с метаданными:
- `chunk_id` — ID чанка
- `processed_doc_id` — ID документа
- `unit_id` — ID структурной единицы
- `text` — текст чанка (для отладки)
- В одной коллекции с чанками могут храниться **векторы юнитов** (после RAPTOR): в payload задаётся тип объекта, например `object_type: "chunk" | "unit"`; для юнита вектор считается по **тексту RAPTOR-резюме**, а не по полному тексту главы.

Пошаговый разбор записи из пайплайна (PG / ES / Qdrant) — в **[pipeline_storage_summary.md](../processing/pipeline_storage_summary.md)**; реализация — `src/kirana/processing/steps/storage_step.py`.

## Исключения (`exceptions.py`)

### Иерархия исключений

Исключения организованы в иерархию для удобной обработки:

```
DatabaseError (базовое)
├── DuplicateError — нарушение уникальности (UNIQUE constraint)
├── NotFoundError — запись не найдена
├── ConstraintViolationError — нарушение других ограничений (CHECK, FOREIGN KEY)
└── RepositoryError — ошибки логики репозитория
```

### Зачем иерархия?

Иерархия исключений позволяет:
- Обрабатывать ошибки на разных уровнях (конкретные vs общие)
- Логировать разные типы ошибок по-разному
- Возвращать понятные HTTP статусы в API (404 для NotFound, 409 для Duplicate)

### Использование

```python
from kirana.database.exceptions import NotFoundError, DuplicateError

try:
    document = await repo.get_by_id(doc_id)
except NotFoundError:
    # Обработка "не найдено"
    pass
except DuplicateError:
    # Обработка дубликата
    pass
```

## Схемы данных (`schemas.py`)

### Зачем Pydantic схемы для БД?

Pydantic схемы используются для:
- **Валидации данных** перед сохранением в БД
- **Сериализации** данных из БД для API
- **Типизации** данных на уровне приложения

### Типы схем

1. **Base** — базовая схема с общими полями
2. **Create** — схема для создания (без ID, с обязательными полями)
3. **Read** — схема для чтения (с ID, с опциональными полями)
4. **Update** — схема для обновления (все поля опциональны)

### Паттерн CRUD схем

Этот паттерн позволяет:
- Валидировать данные на входе (Create, Update)
- Контролировать, какие поля возвращаются (Read)
- Избежать случайного изменения ID при обновлении

### Пример

```python
# Создание
create_data = ProcessedDocumentCreate(
    source_id=uuid,
    title="Book Title",
    authors=["Author"]
)
doc = await repo.create(create_data)

# Чтение
read_doc: ProcessedDocumentRead = await repo.get_by_id(doc_id)

# Обновление
update_data = ProcessedDocumentUpdate(title="New Title")
await repo.update(doc_id, update_data)
```

## Миграции

Миграции Alembic находятся в `migrations/versions/`.

## Тестирование

Тесты находятся в `tests/database/`:
- `postgresql/` — тесты PostgreSQL
- `elastic_search/` — тесты Elasticsearch
- `qdrant/` — тесты Qdrant

По умолчанию database-тесты считаются **интеграционными** (требуют запущенных сервисов).
Чтобы включить их, установите переменную окружения:

`RUN_INTEGRATION_TESTS=1`
