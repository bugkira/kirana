#!/bin/bash
# Скрипт для запуска миграций Alembic

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_repo_root.sh
source "$SCRIPT_DIR/_repo_root.sh"

echo "🔄 Запуск миграций базы данных..."

# Проверка наличия .env файла
if [ ! -f "$ENV_FILE" ]; then
    echo "⚠️  Файл .env не найден!"
    exit 1
fi

# Загрузка переменных окружения (игнорируем комментарии)
set -a
if [ -f "$ENV_FILE" ]; then
    # Используем grep для фильтрации комментариев и пустых строк
    export $(grep -v '^#' "$ENV_FILE" | grep -v '^$' | grep '=' | xargs) 2>/dev/null || true
fi
set +a

# Установка PYTHONPATH для корректного импорта модулей
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH}"

# Переход в директорию с миграциями
cd "$REPO_ROOT/src/kirana/migrations"

# Запуск миграций через poetry (alembic.ini находится в этой директории)
if command -v poetry &> /dev/null; then
    poetry run alembic upgrade head
else
    echo "⚠️  Poetry не найден, пытаюсь использовать системный alembic..."
    alembic upgrade head
fi

echo "✅ Миграции применены!"

