#!/bin/bash
# Скрипт для остановки всей инфраструктуры Kirana

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_repo_root.sh
source "$SCRIPT_DIR/_repo_root.sh"
COMPOSE_FILE="$SCRIPT_DIR/../docker/docker-compose.yml"

echo "🛑 Остановка инфраструктуры Kirana..."

# Переход в директорию с docker compose
cd "$SCRIPT_DIR/../docker"

# Остановка сервисов
if docker compose version &> /dev/null; then
    docker compose --env-file "$ENV_FILE" down
else
    echo "❌ Docker Compose не найден!"
    exit 1
fi

echo "✅ Инфраструктура остановлена!"

