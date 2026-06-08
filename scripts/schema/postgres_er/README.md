# Экспорт схемы PostgreSQL Kirana (для ER-диаграммы)

Файлы для построения схемы **онлайн** или в десктопе (приложение В ВКР).

| Файл | Назначение |
|------|------------|
| `kirana_schema.sql` | Полный DDL с живой БД (`pg_dump --schema-only`) |
| `kirana_schema_for_import.sql` | То же без служебных `\restrict` (удобнее для импорта) |
| `kirana_schema.dbml` | Все 17 таблиц из ORM + связи — для [dbdiagram.io](https://dbdiagram.io) |
| `kirana_er_core.dbml` | Упрощённое ядро (документ → чанки → сущности → G₃) |

## Быстрый старт

### dbdiagram.io (рекомендуется)

1. Откройте https://dbdiagram.io/d
2. **Import** → вставьте содержимое `kirana_er_core.dbml` (компактно) или `kirana_schema.dbml` (полная схема)
3. Экспорт: PNG / PDF / SQL — для вставки в `appendix_c_er_diagram.tex` (landscape)

### Другие сервисы

- **QuickDBD**, **ChartDB**, **SqlDBM** — часто принимают SQL: загрузите `kirana_schema_for_import.sql`
- **pgModeler** (десктоп) — File → Import → SQL
- **DBeaver** — ER-диаграмма по подключению `127.0.0.1:5433`, user `admin`, db `db`

## Три части схемы (для ER в ВКР)

```bash
python3 scripts/schema/postgres_er/split_schema_stars.py
```

`scripts/schema/postgres_er/parts/`:

| Файл | Содержание |
|------|------------|
| `01_document_lifecycle.dbml` | source → processed → units → chunks + глоссарий, онтология, каталог NER, `ner_entity_categories` |
| `02_chunks_and_mentions.dbml` | чанки, упоминания, internal_links, wiki по чанкам |
| `03_entities_and_graph.dbml` | entities, entity_relations, O₀, wiki по сущностям |

Импорт в dbdiagram → PNG → рис. П3.1а–П3.1в в приложении.

## Обновить дамп с контейнера

Контейнер должен быть запущен (`kirana-postgres`):

```bash
cd linter_polygon
./scripts/schema/postgres_er/refresh_schema.sh
```

Или вручную:

```bash
docker exec kirana-postgres pg_dump -U admin -d db --schema-only --no-owner --no-privileges \
  > scripts/schema/postgres_er/kirana_schema.sql
sed -i '/^\\restrict/d;/^\\unrestrict/d' scripts/schema/postgres_er/kirana_schema.sql
cp scripts/schema/postgres_er/kirana_schema.sql scripts/schema/postgres_er/kirana_schema_for_import.sql
PYTHONPATH=src python3 scripts/schema/postgres_er/gen_dbml.py
```

## Подключение к БД

Из `linter_polygon/.env`: `127.0.0.1:5433`, `admin` / `admin`, база `db`.

**Примечание:** в тексте ВКР упоминаются `slot_catalog`, `entity_attributes`, `dr_sessions` — в текущем прототипе они в JSONB (`document_ontologies.payload` и т. п.) или вне PostgreSQL; в дампе только реальные таблицы Alembic.
