#!/bin/sh
# Включить расширение Cite в уже существующей установке (дописать LocalSettings.php).
# Запуск из хоста:
#   docker compose --profile wiki exec mediawiki sh /path/to/mediawiki-enable-cite.sh
# или скопировать в контейнер и выполнить; либо одной строкой:
#   docker compose --profile wiki exec mediawiki sh -c 'test -f /var/www/html/LocalSettings.php && ! grep -qF '\''wfLoadExtension( "Cite" )'\'' /var/www/html/LocalSettings.php && printf "%s\n" "" "// Kirana: Cite" '\''wfLoadExtension( "Cite" );'\'' >> /var/www/html/LocalSettings.php && echo OK || echo skip'

set -eu
LS=/var/www/html/LocalSettings.php
if [ ! -f "$LS" ]; then
  echo "Нет $LS — сначала mediawiki-install." >&2
  exit 1
fi
if grep -qF 'wfLoadExtension( "Cite" )' "$LS"; then
  echo "Cite уже включён."
  exit 0
fi
printf '%s\n' "" "// Kirana: сноски <ref> / <references /> (статьи персонажей)" 'wfLoadExtension( "Cite" );' >> "$LS"
echo "Cite включён в LocalSettings.php."
