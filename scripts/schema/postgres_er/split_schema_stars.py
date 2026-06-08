#!/usr/bin/env python3
"""
Декомпозиция схемы Kirana на 2–3 логических ER-фрагмента (звёзды / конвейер).

Читает kirana_schema.dbml, пишет parts/01_*.dbml … 03_*.dbml (+ .sql).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DBML_IN = ROOT / "kirana_schema.dbml"
SQL_IN = ROOT / "kirana_schema_for_import.sql"
OUT = ROOT / "parts"

TABLE_RE = re.compile(r"^Table (\w+) \{", re.M)
REF_RE = re.compile(r"^Ref: (\w+)\.(\w+) > (\w+)\.(\w+)", re.M)

# Три части по смыслу ВКР (как в примерах dbdiagram), без дробления на 19 файлов
PARTS: list[tuple[str, str, list[str]]] = [
    (
        "01_document_lifecycle",
        "Документ и конвейер: от файла до фрагментов, метаданные, глоссарий, онтология",
        [
            "source_documents",
            "processed_documents",
            "structural_units",
            "chunks",
            "document_global_entity_catalogs",
            "document_ontologies",
            "document_glossary_runs",
            "document_glossary_entries",
            "ner_entity_categories",  # изолированный справочник (как alembic в примере)
        ],
    ),
    (
        "02_chunks_and_mentions",
        "Фрагменты: чанки, упоминания, внутренние ссылки, wiki по чанкам",
        [
            "processed_documents",
            "structural_units",
            "chunks",
            "internal_links",
            "named_entity_mentions",
            "fandom_wiki_chunk_extractions",
        ],
    ),
    (
        "03_entities_and_graph",
        "Сущности и граф: каноны, G₃, O₀, wiki по сущностям",
        [
            "processed_documents",
            "chunks",
            "entities",
            "named_entity_mentions",
            "entity_relations",
            "document_ontology_entity_schemas",
            "fandom_wiki_entity_drafts",
            "fandom_wiki_entity_merged",
        ],
    ),
]


def parse_dbml(text: str) -> tuple[dict[str, str], list[tuple[str, str, str, str]]]:
    tables: dict[str, str] = {}
    for m in TABLE_RE.finditer(text):
        name = m.group(1)
        start = m.start()
        end = text.find("\n}\n", start)
        end = len(text) if end == -1 else end + 3
        tables[name] = text[start:end].strip()
    refs = [m.groups() for m in REF_RE.finditer(text)]
    return tables, refs  # type: ignore[return-value]


def emit_dbml(
    slug: str,
    title: str,
    table_names: set[str],
    all_tables: dict[str, str],
    all_refs: list[tuple[str, str, str, str]],
) -> str:
    lines = [f"// {title}", f"// Часть: {slug}", ""]
    for name in sorted(table_names):
        if name in all_tables:
            lines.append(all_tables[name])
            lines.append("")
    for fr, fc, tr, tc in all_refs:
        if fr in table_names and tr in table_names:
            lines.append(f"Ref: {fr}.{fc} > {tr}.{tc}")
    return "\n".join(lines).strip() + "\n"


def extract_sql_tables(sql: str, table_names: set[str]) -> str:
    blocks: dict[str, str] = {}
    for name in table_names:
        m = re.search(rf"(CREATE TABLE public\.{name} \([\s\S]*?\);\n)", sql)
        if m:
            blocks[name] = m.group(1)
    fk_lines: list[str] = []
    for line in sql.splitlines():
        if "REFERENCES public." not in line and "ALTER TABLE ONLY public." not in line:
            continue
        tbl_m = re.search(r"ALTER TABLE ONLY public\.(\w+)", line)
        ref_m = re.search(r"REFERENCES public\.(\w+)", line)
        if tbl_m and tbl_m.group(1) in table_names:
            if ref_m is None or ref_m.group(1) in table_names:
                fk_lines.append(line)
    parts = [f"-- {', '.join(sorted(table_names))}", ""]
    for name in sorted(table_names):
        if name in blocks:
            parts.append(blocks[name])
    if fk_lines:
        parts.append("\n-- FK внутри фрагмента\n")
        parts.extend(fk_lines)
    return "\n".join(parts) + "\n"


def main() -> None:
    dbml_text = DBML_IN.read_text(encoding="utf-8")
    sql_text = SQL_IN.read_text(encoding="utf-8") if SQL_IN.exists() else ""
    all_tables, all_refs = parse_dbml(dbml_text)

    if OUT.exists():
        for old in OUT.glob("*"):
            if old.is_file():
                old.unlink()

    OUT.mkdir(parents=True, exist_ok=True)
    index = [
        "# Три части схемы PostgreSQL Kirana",
        "",
        "Полная схема разбита на **3** ER-листа для dbdiagram.io (не 19).",
        "",
    ]
    for slug, title, names in PARTS:
        tset = set(names)
        (OUT / f"{slug}.dbml").write_text(
            emit_dbml(slug, title, tset, all_tables, all_refs), encoding="utf-8"
        )
        if sql_text:
            (OUT / f"{slug}.sql").write_text(
                extract_sql_tables(sql_text, tset), encoding="utf-8"
            )
        index.append(f"## `{slug}.dbml`")
        index.append(f"{title}.")
        index.append("")
        index.append("Таблицы: `" + "`, `".join(sorted(tset)) + "`.")
        index.append("")

    (OUT / "PARTS_INDEX.md").write_text("\n".join(index), encoding="utf-8")
    print(f"OK: 3 parts in {OUT}")


if __name__ == "__main__":
    main()
