#!/bin/bash
# Скрипт для перезапуска всей инфраструктуры Kirana

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "🔄 Перезапуск инфраструктуры Kirana..."

# Остановка
"$SCRIPT_DIR/stop.sh"

# Небольшая задержка
sleep 2

# Запуск
"$SCRIPT_DIR/start.sh"













