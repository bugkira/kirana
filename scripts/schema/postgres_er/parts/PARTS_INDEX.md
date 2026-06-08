# Три части схемы PostgreSQL Kirana

Полная схема разбита на **3** ER-листа для dbdiagram.io (не 19).

## `01_document_lifecycle.dbml`
Документ и конвейер: от файла до фрагментов, метаданные, глоссарий, онтология.

Таблицы: `chunks`, `document_global_entity_catalogs`, `document_glossary_entries`, `document_glossary_runs`, `document_ontologies`, `ner_entity_categories`, `processed_documents`, `source_documents`, `structural_units`.

## `02_chunks_and_mentions.dbml`
Фрагменты: чанки, упоминания, внутренние ссылки, wiki по чанкам.

Таблицы: `chunks`, `fandom_wiki_chunk_extractions`, `internal_links`, `named_entity_mentions`, `processed_documents`, `structural_units`.

## `03_entities_and_graph.dbml`
Сущности и граф: каноны, G₃, O₀, wiki по сущностям.

Таблицы: `chunks`, `document_ontology_entity_schemas`, `entities`, `entity_relations`, `fandom_wiki_entity_drafts`, `fandom_wiki_entity_merged`, `named_entity_mentions`, `processed_documents`.
