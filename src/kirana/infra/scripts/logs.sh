#!/bin/bash
# Скрипт для просмотра логов сервисов

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_repo_root.sh
source "$SCRIPT_DIR/_repo_root.sh"
COMPOSE_FILE="$SCRIPT_DIR/../docker/docker-compose.yml"

# Имя сервиса (опционально)
SERVICE="${1:-}"

# Переход в директорию с docker compose
cd "$SCRIPT_DIR/../docker"

if docker compose version &> /dev/null; then
    DOCKER_COMPOSE_CMD="docker compose"
else
    echo "❌ Docker Compose не найден!"
    exit 1
fi

if [ -z "$SERVICE" ]; then
    echo "📋 Просмотр логов всех сервисов (Ctrl+C для выхода)..."
    echo ""
    $DOCKER_COMPOSE_CMD --env-file "$ENV_FILE" logs -f
else
    echo "📋 Просмотр логов сервиса: $SERVICE (Ctrl+C для выхода)..."
    echo ""
    $DOCKER_COMPOSE_CMD --env-file "$ENV_FILE" logs -f "$SERVICE"
fi

