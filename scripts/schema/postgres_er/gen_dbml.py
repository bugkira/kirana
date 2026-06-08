#!/usr/bin/env python3
"""Сгенерировать kirana_schema.dbml из SQLAlchemy models."""
from __future__ import annotations

from pathlib import Path

from kirana.database.postgres.models import Base


def col_type(c) -> str:
    t = str(c.type).lower()
    if "uuid" in t:
        return "uuid"
    if "jsonb" in t:
        return "jsonb"
    if "array" in t:
        return "uuid[]" if "uuid" in t else "text[]"
    if "varchar" in t or "string" in t:
        return "varchar"
    if "timestamp" in t:
        return "timestamptz"
    if "integer" in t:
        return "int"
    if "float" in t:
        return "float"
    if "boolean" in t:
        return "bool"
    if "text" in t:
        return "text"
    return "text"


def main() -> None:
    lines = [
        "// Kirana PostgreSQL — from SQLAlchemy models",
        "// https://dbdiagram.io",
        "",
    ]
    for table in Base.metadata.sorted_tables:
        lines.append(f"Table {table.name} {{")
        for col in table.columns:
            flags: list[str] = []
            if col.primary_key:
                flags.append("pk")
            if not col.nullable and not col.primary_key:
                flags.append("not null")
            flag_s = f" [{', '.join(flags)}]" if flags else ""
            lines.append(f"  {col.name} {col_type(col)}{flag_s}")
        lines.append("}")
        lines.append("")

    for table in Base.metadata.sorted_tables:
        for col in table.columns:
            for fk in col.foreign_keys:
                parent, child = fk.target_fullname.rsplit(".", 1)
                lines.append(f"Ref: {table.name}.{col.name} > {parent}.{child}")

    out = Path(__file__).resolve().parent / "kirana_schema.dbml"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(Base.metadata.tables)} tables)")


if __name__ == "__main__":
    main()
