# PostgreSQL модуль

Работа с PostgreSQL: модели, репозитории, сессии.

## Структура

```
postgres/
├── models.py         # SQLAlchemy ORM модели
├── repositories.py   # Репозитории для работы с данными
└── session.py        # Управление сессиями
```

## Модели

### SourceDocument

Исходный документ перед обработкой.

**Поля:**
- `source_id` (UUID, PK) — уникальный идентификатор
- `filepath` (Text) — путь к файлу
- `original_filename` (Text) — исходное имя файла
- `original_format` (String) — формат файла
- `processing_status` (String) — статус обработки (`pending`, `processing`, `completed`, `failed`)
- `added_timestamp` (DateTime) — время добавления
- `error_message` (Text) — сообщение об ошибке (если есть)

**Связи:**
- `processed_document` (1:1) — связанный обработанный документ

### ProcessedDocument

Обработанный документ с метаданными.

**Поля:**
- `processed_doc_id` (UUID, PK) — уникальный идентификатор
- `source_id` (UUID, FK, UNIQUE) — ссылка на исходный документ
- `processed_filepath` (Text) — путь к обработанному файлу
- `processed_format` (String) — формат обработанного файла
- `detected_language` (String) — определенный язык
- `raw_metadata` (JSONB) — сырые метаданные
- `title` (Text) — название книги
- `authors` (ARRAY[Text]) — авторы
- `series_title` (Text) — название серии
- `series_number` (Integer) — номер в серии

**Связи:**
- `source_document` (1:1) — исходный документ
- `structural_units` (1:N) — структурные единицы
- `chunks` (1:N) — чанки

### StructuralUnit

Структурная единица документа (часть, глава, раздел).

**Поля:**
- `unit_id` (UUID, PK) — уникальный идентификатор
- `processed_doc_id` (UUID, FK) — ссылка на документ
- `parent_unit_id` (UUID, FK, nullable) — ссылка на родительскую единицу (иерархия)
- `unit_type` (String) — тип единицы (`part`, `chapter`, `section`, etc.)
- `sequence_order` (Integer) — порядок в документе
- `title` (Text) — заголовок
- `parsing_method` (String) — метод парсинга

**Связи:**
- `processed_document` (N:1) — документ
- `parent_unit` (N:1, self) — родительская единица
- `child_units` (1:N, self) — дочерние единицы
- `chunks` (1:N) — чанки этой единицы

**Иерархия:**
Структурные единицы образуют дерево через `parent_unit_id`. Это позволяет представлять структуру книги: части → главы → разделы.

### Chunk

Чанк текста из структурной единицы.

**Поля:**
- `chunk_id` (UUID, PK) — уникальный идентификатор
- `unit_id` (UUID, FK) — ссылка на структурную единицу
- `processed_doc_id` (UUID, FK) — денормализованное поле для быстрого доступа
- `sequence_order_in_unit` (Integer) — порядок в единице
- `chunking_method` (String) — метод чанкинга
- `token_count` (Integer) — количество токенов

**Связи:**
- `structural_unit` (N:1) — структурная единица
- `processed_document` (N:1) — документ
- `mentions` (1:N) — именованные сущности
- `outgoing_links` (1:N) — исходящие ссылки
- `incoming_links` (1:N) — входящие ссылки

### NamedEntityMention

Упоминание именованной сущности в чанке.

**Поля:**
- `mention_id` (UUID, PK) — уникальный идентификатор
- `chunk_id` (UUID, FK) — ссылка на чанк
- `entity_text` (Text) — текст сущности
- `entity_type` (String) — тип сущности (`PERSON`, `LOCATION`, `ORGANIZATION`, etc.)
- `start_offset_in_chunk` (Integer) — начало в чанке
- `end_offset_in_chunk` (Integer) — конец в чанке
- `ner_model_used` (String) — использованная модель NER

**Связи:**
- `chunk` (N:1) — чанк

### InternalLink

Внутренняя ссылка между чанками.

**Поля:**
- `link_id` (UUID, PK) — уникальный идентификатор
- `source_chunk_id` (UUID, FK) — исходный чанк
- `target_chunk_id` (UUID, FK) — целевой чанк
- `link_context` (Text) — контекст ссылки
- `link_type` (String) — тип ссылки

**Ограничения:**
- `source_chunk_id <> target_chunk_id` — чанк не может ссылаться сам на себя

**Связи:**
- `source_chunk` (N:1) — исходный чанк
- `target_chunk` (N:1) — целевой чанк

## Репозитории

### BaseRepository

Базовый репозиторий с общими методами:
- `create()` — создание записи
- `get()` — получение по ID
- `list()` — список записей
- `update()` — обновление
- `delete()` — удаление

### SourceDocumentRepository

- `create()` — создание исходного документа
- `get()` — получение по `source_id`
- `update_status()` — обновление статуса обработки

### ProcessedDocumentRepository

- `create()` — создание обработанного документа
- `get_by_source_id()` — получение по `source_id`
- `list()` — список документов

### StructuralUnitRepository

- `create()` — создание структурной единицы
- `get()` — получение по `unit_id`
- `list_by_document()` — список единиц документа
- `get_hierarchy()` — получение иерархии (в планах)

### ChunkRepository

- `create()` — создание чанка
- `get()` — получение по `chunk_id`
- `list_by_unit()` — список чанков единицы
- `list_by_document()` — список чанков документа

## Сессии

### db_session_manager

Асинхронный менеджер сессий SQLAlchemy.

**Использование:**

```python
from src.kirana.database.postgres.session import db_session_manager

async with db_session_manager.session() as session:
    # Работа с сессией
    pass
```

## Миграции

Миграции Alembic находятся в `migrations/versions/`.

**Создание миграции:**

```bash
alembic revision --autogenerate -m "description"
```

**Применение миграций:**

```bash
alembic upgrade head
```

## Тестирование

Тесты находятся в `tests/database/postgresql/`:
- `test_00_psql_repositories_initial.py` — тесты репозиториев
