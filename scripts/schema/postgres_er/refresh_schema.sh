#!/usr/bin/env bash
# Обновить SQL-дамп и DBML из kirana-postgres
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/scripts/schema/postgres_er"
cd "$ROOT"

if ! docker ps --format '{{.Names}}' | grep -qx kirana-postgres; then
  echo "kirana-postgres не запущен. Запустите: docker compose -f src/kirana/infra/docker/docker-compose.yml up -d postgres" >&2
  exit 1
fi

docker exec kirana-postgres pg_dump -U admin -d db --schema-only --no-owner --no-privileges \
  > "$OUT/kirana_schema.sql"
sed -i '/^\\restrict/d;/^\\unrestrict/d' "$OUT/kirana_schema.sql"
cp "$OUT/kirana_schema.sql" "$OUT/kirana_schema_for_import.sql"
PYTHONPATH=src python3 "$OUT/gen_dbml.py"
echo "OK: $OUT/kirana_schema.sql + kirana_schema.dbml"
