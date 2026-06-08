#!/bin/sh
# Автоустановка MediaWiki через CLI (php maintenance/run.php install).
# Официальный способ: https://www.mediawiki.org/wiki/Manual:Install.php
# Запускается однократно в контейнере mediawiki-install; при наличии LocalSettings.php — no-op.

set -eu

if [ -f /var/www/html/LocalSettings.php ]; then
  echo "MediaWiki: LocalSettings.php уже есть — пропускаем установку."
  exit 0
fi

if [ ! -f /var/www/html/api.php ]; then
  echo "MediaWiki: нет api.php в /var/www/html — сначала должен отработать mediawiki-html-init." >&2
  exit 1
fi

PASS="${MEDIAWIKI_ADMIN_PASSWORD:-}"
if [ -z "$PASS" ]; then
  echo "MediaWiki: задайте MEDIAWIKI_ADMIN_PASSWORD в .env (см. env.example)." >&2
  exit 1
fi

cd /var/www/html

DBHOST="${MEDIAWIKI_DB_HOST:-mediawiki-mariadb}"
DBNAME="${MEDIAWIKI_DB_NAME:-mediawiki}"
DBUSER="${MEDIAWIKI_DB_USER:-mediawiki}"
DBPASS="${MEDIAWIKI_DB_PASSWORD:-mediawiki}"
SERVER="${MEDIAWIKI_PUBLIC_URL:-http://localhost:8080}"
LANG="${MEDIAWIKI_LANG:-en}"
SITE_NAME="${MEDIAWIKI_SITE_NAME:-Kirana Wiki}"
ADMIN_NAME="${MEDIAWIKI_ADMIN_USER:-Wikiadmin}"
# Пустой путь = вики в корне виртуального хоста (http://host:port/)
SCRIPT_PATH="${MEDIAWIKI_SCRIPT_PATH-}"

echo "MediaWiki: запуск CLI-установки (БД $DBUSER@$DBHOST/$DBNAME, вики «$SITE_NAME»)..."

php maintenance/run.php install \
  --dbtype=mysql \
  --dbserver="$DBHOST" \
  --dbname="$DBNAME" \
  --dbuser="$DBUSER" \
  --dbpass="$DBPASS" \
  --server="$SERVER" \
  --scriptpath="$SCRIPT_PATH" \
  --lang="$LANG" \
  --pass="$PASS" \
  "$SITE_NAME" \
  "$ADMIN_NAME"

chown www-data:www-data /var/www/html/LocalSettings.php 2>/dev/null || true

# Шаблон Kirana character infobox использует {{#if:}} — встроенное расширение ParserFunctions.
if [ -f /var/www/html/LocalSettings.php ] && ! grep -qF "ParserFunctions" /var/www/html/LocalSettings.php; then
  printf '%s\n' "" "// Kirana: {{#if:}} в шаблоне инфобокса" 'wfLoadExtension( "ParserFunctions" );' >> /var/www/html/LocalSettings.php
  echo "MediaWiki: включён ParserFunctions в LocalSettings.php."
fi

# Сноски Kirana (fandom_wiki): <ref>, <references /> — встроенное расширение Cite.
if [ -f /var/www/html/LocalSettings.php ] && ! grep -qF 'wfLoadExtension( "Cite" )' /var/www/html/LocalSettings.php; then
  printf '%s\n' "" "// Kirana: сноски <ref> / <references /> (статьи персонажей)" 'wfLoadExtension( "Cite" );' >> /var/www/html/LocalSettings.php
  echo "MediaWiki: включён Cite в LocalSettings.php."
fi

echo "MediaWiki: установка завершена."
