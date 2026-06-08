# Локальная MediaWiki (опциональный профиль)

Kirana может публиковать человекочитаемые страницы (например, персонажей) в **локальную MediaWiki**. Инфраструктура описана в коде и скриптах; стандартный стек приложения профиль `wiki` **не поднимает**.

## Запуск

- Compose: `src/kirana/infra/docker/docker-compose.yml`, профиль **`wiki`**.
- Переменные: блок MediaWiki в `src/kirana/infra/env.example` → скопируйте в `src/kirana/.env` (как для остальной инфры).

```bash
make -C src/kirana/infra wiki-up
```

Остановка только вики:

```bash
make -C src/kirana/infra wiki-down
```

Первичная установка MediaWiki выполняется контейнером `mediawiki-install` (CLI `install.php`). Если том уже содержит `LocalSettings.php`, шаг пропускается. Подробности см. в `src/kirana/infra/docker/mediawiki-install.sh`.

Задайте в `.env` как минимум `MEDIAWIKI_ADMIN_PASSWORD`, `MEDIAWIKI_PUBLIC_URL` (согласованно с портом, например `http://localhost:9080`). После старта войдите под `MEDIAWIKI_ADMIN_USER` / `MEDIAWIKI_ADMIN_PASSWORD`.

Бот для Action API создаётся скриптом `src/kirana/infra/docker/mediawiki-bot-init.sh`; учётные данные бота — `MEDIAWIKI_BOT_USER`, `MEDIAWIKI_BOT_PASSWORD`.

## Публикация из Kirana

### Один прогон (рекомендуется)

Скрипт **`scripts/wiki_sync.py`** вызывает по очереди публикацию черновиков fandom_wiki (по умолчанию `--all-drafts`), затем stand-страницу из репозитория. Шаблоны вики — только с флагом `--with-templates`.

```bash
# из корня репозитория
poetry run python scripts/wiki_sync.py
poetry run python scripts/wiki_sync.py --dry-run
poetry run python scripts/wiki_sync.py --with-templates
poetry run python scripts/wiki_sync.py --processed-doc-id <UUID> --skip-stand
```

Через Makefile инфраструктуры (тот же `.env` в корне репо):

```bash
make -C src/kirana/infra wiki-sync
make -C src/kirana/infra wiki-sync ARGS="--dry-run"
make -C src/kirana/infra wiki-sync ARGS="--with-templates --skip-stand"
```

- Скрипт: `scripts/publish_fandom_wiki_to_mediawiki.py`
- Настройки API и бота: `src/kirana/config/settings.py` (префикс `mediawiki_` / переменные `MEDIAWIKI_*` в env)
- Рендер wikitext: пакет `kirana.mediawiki`

Шаблон инфобокса в вики (режим `template` по умолчанию в настройках):

```bash
poetry run python scripts/mediawiki_upload_kirana_infobox_template.py --dry-run
poetry run python scripts/mediawiki_upload_kirana_infobox_template.py
```

Путь к исходному `.wikitext` по умолчанию задан в **`scripts/mediawiki_upload_kirana_infobox_template.py`** (аргумент `--source` при необходимости).

Примеры публикации:

```bash
poetry run python scripts/publish_fandom_wiki_to_mediawiki.py --processed-doc-id <UUID> --dry-run
poetry run python scripts/publish_fandom_wiki_to_mediawiki.py --processed-doc-id <UUID>
```

### Страницы стенда (не из fandom_wiki)

Чтобы завести в вики **человекочитаемую** страницу про проверки стенда (например, Deep Research по «Пиковой даме»), есть готовый wikitext и скрипт:

```bash
poetry run python scripts/mediawiki_publish_stand_page.py --dry-run
poetry run python scripts/mediawiki_publish_stand_page.py
```

По умолчанию публикуется файл `scripts/mediawiki_pages/kirana_deep_research_smoke_pikovaya_dama.wikitext` под заголовком «Kirana: Deep Research — проверка на «Пиковой даме»». Свой вариант: `--title "…"` и `--source путь/к/файлу.wikitext`.

Дополнительные флаги публикации (редиректы, navbox, внутренние ссылки) — см. те же переменные `MEDIAWIKI_*` в `settings.py` / `env.example`.

## Данные для проверки

Для фиксированного состояния БД: `poetry run python scripts/stand_snapshot.py save --label <имя>` / `restore --label <имя> --yes`. Сценарии обработки документов — в `scripts/`.

## Связанные документы

- [infra/README.md](README.md) — общая инфраструктура
