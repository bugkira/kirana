# Makefile для управления инфраструктурой Kirana

.PHONY: help start stop restart logs migrate setup health-check clean build run-app worker check-status deploy wiki-up wiki-down wiki-sync

# Переменные
SCRIPT_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
REPO_ROOT := $(shell cd $(SCRIPT_DIR)/../../.. && pwd)
COMPOSE_FILE := $(SCRIPT_DIR)/docker/docker-compose.yml
ENV_FILE := $(REPO_ROOT)/.env

help: ## Показать справку
	@echo "🚀 Kirana Infrastructure Management"
	@echo ""
	@echo "Доступные команды:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""

setup: ## Первоначальная настройка инфраструктуры
	@$(SCRIPT_DIR)/scripts/setup.sh

start: ## Запустить всю инфраструктуру
	@$(SCRIPT_DIR)/scripts/start.sh

stop: ## Остановить всю инфраструктуру
	@$(SCRIPT_DIR)/scripts/stop.sh

restart: ## Перезапустить всю инфраструктуру
	@$(SCRIPT_DIR)/scripts/restart.sh

logs: ## Просмотр логов всех сервисов (использование: make logs SERVICE=api)
	@if [ -z "$(SERVICE)" ]; then \
		$(SCRIPT_DIR)/scripts/logs.sh; \
	else \
		$(SCRIPT_DIR)/scripts/logs.sh $(SERVICE); \
	fi

migrate: ## Применить миграции базы данных
	@$(SCRIPT_DIR)/scripts/migrate.sh

health-check: ## Проверить здоровье всех сервисов
	@$(SCRIPT_DIR)/scripts/health-check.sh

build: ## Пересобрать Docker образы
	@cd $(SCRIPT_DIR)/docker && \
	if docker compose version &> /dev/null; then \
		DOCKER_BUILDKIT=1 COMPOSE_DOCKER_CLI_BUILD=1 docker compose --env-file $(ENV_FILE) build; \
	else \
		echo "❌ Docker Compose не найден!"; exit 1; \
	fi

clean: ## Остановить и удалить все контейнеры и volumes
	@echo "🧹 Очистка инфраструктуры..."
	@cd $(SCRIPT_DIR)/docker && \
	if docker compose version &> /dev/null; then \
		docker compose --env-file $(ENV_FILE) down -v; \
	else \
		echo "❌ Docker Compose не найден!"; exit 1; \
	fi
	@echo "✅ Очистка завершена"

ps: ## Показать статус всех сервисов
	@cd $(SCRIPT_DIR)/docker && \
	if docker compose version &> /dev/null; then \
		docker compose --env-file $(ENV_FILE) ps; \
	else \
		echo "❌ Docker Compose не найден!"; exit 1; \
	fi

check: ## Проверить доступность всех сервисов
	@$(SCRIPT_DIR)/scripts/check-services.sh

run-app: start ## Запустить приложение (API + Celery + Streamlit) - алиас для start (Docker)
	@echo "✅ Приложение запущено в Docker контейнерах"
	@echo "📊 Доступные сервисы:"
	@echo "   - API: http://localhost:$${API_PORT:-8000}"
	@echo "   - API Docs: http://localhost:$${API_PORT:-8000}/docs"
	@echo "   - Streamlit UI: http://localhost:$${STREAMLIT_PORT:-8501}"
	@echo "   - Flower: http://localhost:$${FLOWER_PORT:-5555}"

worker: ## Показать статус Celery worker (в Docker)
	@cd $(SCRIPT_DIR)/docker && \
	if docker compose version &> /dev/null; then \
		docker compose --env-file $(ENV_FILE) logs -f celery-worker; \
	else \
		echo "❌ Docker Compose не найден!"; exit 1; \
	fi

check-status: ## Проверить статус системы
	@$(SCRIPT_DIR)/scripts/check-status.sh

deploy: ## Полное развертывание инфраструктуры (setup + build + start + migrate)
	@echo "🚀 Полное развертывание инфраструктуры Kirana..."
	@echo ""
	@echo "📋 Шаг 1/4: Настройка..."
	@$(MAKE) setup
	@echo ""
	@echo "🔨 Шаг 2/4: Сборка Docker образов..."
	@$(MAKE) build
	@echo ""
	@echo "▶️  Шаг 3/4: Запуск инфраструктуры..."
	@$(MAKE) start
	@echo ""
	@echo "⏳ Ожидание готовности сервисов (30 секунд)..."
	@sleep 30
	@echo ""
	@echo "🔄 Шаг 4/4: Применение миграций..."
	@$(MAKE) migrate
	@echo ""
	@echo "✅ Развертывание завершено!"
	@echo ""
	@echo "📊 Проверка статуса сервисов..."
	@$(MAKE) health-check
	@echo ""
	@echo "🎉 Готово! Инфраструктура развернута и готова к работе."

up: start ## Алиас для start
down: stop ## Алиас для stop

wiki-up: ## Запустить MediaWiki + MariaDB (compose profile wiki)
	@echo "📖 MediaWiki (profile wiki)..."
	@cd $(SCRIPT_DIR)/docker && \
	if docker compose version &> /dev/null; then \
		docker compose --env-file $(ENV_FILE) --profile wiki up -d mediawiki; \
		echo "Вики: http://localhost:$${MEDIAWIKI_PORT:-8080} (первичная установка: см. mediawiki-install в compose)."; \
	else \
		echo "❌ Docker Compose не найден!"; exit 1; \
	fi

wiki-down: ## Остановить контейнеры MediaWiki (тот же compose, profile wiki)
	@cd $(SCRIPT_DIR)/docker && \
	if docker compose version &> /dev/null; then \
		docker compose --env-file $(ENV_FILE) --profile wiki stop mediawiki mediawiki-mariadb 2>/dev/null || true; \
		echo "✅ Сервисы MediaWiki остановлены (тома сохранены)."; \
	else \
		echo "❌ Docker Compose не найден!"; exit 1; \
	fi

wiki-sync: ## Залить в вики: все черновики fandom_wiki + stand-страница (передайте ARGS="--dry-run" и т.д.)
	@echo "📤 MediaWiki sync (из корня репо, poetry)..."
	@cd $(REPO_ROOT) && poetry run python scripts/wiki_sync.py $(ARGS)