#!/bin/bash
# Скрипт для первоначальной настройки инфраструктуры

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_repo_root.sh
source "$SCRIPT_DIR/_repo_root.sh"
ENV_EXAMPLE="$REPO_ROOT/mvp.env.example"
if [ ! -f "$ENV_EXAMPLE" ]; then
    ENV_EXAMPLE="$SCRIPT_DIR/../env.example"
fi

echo "⚙️  Настройка инфраструктуры Kirana..."
echo ""

# Проверка наличия .env файла
if [ ! -f "$ENV_FILE" ]; then
    echo "📋 Создание .env файла из шаблона..."
    if [ -f "$ENV_EXAMPLE" ]; then
        cp "$ENV_EXAMPLE" "$ENV_FILE"
        echo "✅ Файл .env создан из шаблона"
        echo "⚠️  Не забудьте заполнить необходимые переменные (особенно пароли и API ключи)!"
    else
        echo "❌ Шаблон env.example не найден!"
        exit 1
    fi
else
    echo "✅ Файл .env уже существует"
fi

echo ""
echo "🔧 Проверка зависимостей..."

# Проверка Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker не установлен!"
    exit 1
fi
echo "✅ Docker установлен"

# Проверка Docker Compose
if ! docker compose version &> /dev/null; then
    echo "❌ Docker Compose не установлен!"
    exit 1
fi
echo "✅ Docker Compose установлен"

# Проверка Poetry (для миграций)
if ! command -v poetry &> /dev/null; then
    echo "⚠️  Poetry не установлен (нужен для миграций)"
else
    echo "✅ Poetry установлен"
fi

echo ""
echo "✅ Настройка завершена!"
echo ""
echo "📝 Следующие шаги:"
echo "   1. Отредактируйте .env в корне репозитория и заполните необходимые переменные"
echo "   2. Запустите инфраструктуру: make -C src/kirana/infra start"
echo "   3. Примените миграции: make -C src/kirana/infra migrate"

