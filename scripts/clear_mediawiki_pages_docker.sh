#!/usr/bin/env bash
# Удаление страниц main namespace через maintenance/deleteBatch.php (Wikiadmin в контейнере).
# У бота KiranaBot обычно нет права delete через API — этот путь надёжен для локального стенда.
#
# Использование:
#   ./scripts/clear_mediawiki_pages_docker.sh /tmp/titles.txt
# где titles.txt — по одному заголовку страницы на строку (список подготовить вручную;
# не включать Main Page / Заглавная).
#
# Пример:
#   ./scripts/clear_mediawiki_pages_docker.sh /tmp/mw_del.txt

set -euo pipefail
CONTAINER="${MEDIAWIKI_CONTAINER:-kirana-mediawiki}"
ADMIN="${MEDIAWIKI_ADMIN_USER:-Wikiadmin}"
LIST="${1:?укажите файл со списком заголовков}"

docker cp "$LIST" "$CONTAINER:/tmp/mw_delete_titles.txt"
docker exec "$CONTAINER" php /var/www/html/maintenance/run.php deleteBatch.php /tmp/mw_delete_titles.txt \
  --u "$ADMIN" \
  --r "Kirana: очистка main namespace"
