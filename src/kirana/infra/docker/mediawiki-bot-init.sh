#!/bin/sh
# Создаёт/обновляет технического пользователя с флагом bot для Action API (импорт из Kirana).
# https://www.mediawiki.org/wiki/Manual:CreateAndPromote.php
set -eu

if [ ! -f /var/www/html/LocalSettings.php ]; then
  echo "MediaWiki bot-init: нет LocalSettings.php — сначала должен отработать mediawiki-install." >&2
  exit 1
fi

USER="${MEDIAWIKI_BOT_USER:-KiranaBot}"
PASS="${MEDIAWIKI_BOT_PASSWORD:-}"

if [ -z "$PASS" ]; then
  echo "MediaWiki bot-init: задайте MEDIAWIKI_BOT_PASSWORD в .env (см. env.example)." >&2
  exit 1
fi

cd /var/www/html

# Уже развёрнутая вики: добавить ParserFunctions, если ещё нет (шаблоны Kirana с #if).
if ! grep -qF "ParserFunctions" /var/www/html/LocalSettings.php; then
  printf '%s\n' "" "// Kirana: {{#if:}} в шаблоне инфобокса" 'wfLoadExtension( "ParserFunctions" );' >> /var/www/html/LocalSettings.php
  echo "MediaWiki bot-init: добавлен wfLoadExtension( ParserFunctions )."
fi

echo "MediaWiki bot-init: createAndPromote «$USER» (--bot --force)..."
php maintenance/run.php createAndPromote "$USER" "$PASS" --bot --force
echo "MediaWiki bot-init: готово."
