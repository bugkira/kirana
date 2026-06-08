# Контракт входного файла FB2 (MVP)

MVP поддерживает **только FictionBook 2.0 (`.fb2`)** как формат с полноценным парсером. Остальные расширения в API не дают гарантии извлечения реального текста из файла.

## Эталон

Эталон в git: [`tests/fixtures/mvp_golden.fb2`](../tests/fixtures/mvp_golden.fb2) (~2 KB). Для ingest через API/worker скопируйте его в `src/kirana/library/raw/mvp_golden.fb2` (каталог `library/` локальный, в `.gitignore`) или передайте абсолютный путь к fixture с хоста.

Пути при запуске в Docker (тот же volume, что у API и Celery worker):

- В контейнере: `/app/src/kirana/library/raw/mvp_golden.fb2`
- С хоста (smoke без Docker): `tests/fixtures/mvp_golden.fb2`

## Ожидания к разметке

1. **Валидный XML** в кодировке UTF-8 (или совместимой), который успешно разбирается `defusedxml.ElementTree`.
2. **Корневой элемент** с namespace FictionBook 2.0: `http://www.gribuser.ru/xml/fictionbook/2.0` (как в эталоне). Парсер также пробует пути без префикса `fb:` для `body` и `section`.
3. **Метаданные** (для `preprocessing_step`):
   - Блок `description` с вложенным `title-info`.
   - Желательно: `book-title`, `author`, `lang` — для предсказуемого `ExtractedMetadata`.
4. **Тело книги**: один или несколько элементов `body`. Внутри — вложенные `section` с опциональным дочерним `title`.
5. **Если нет ни одной `section` в `body`**: парсер забирает весь текст первого `body` одним юнитом (`fb2_full_body`).

## Вне гарантий

- Нестандартные или битые FB2, пустой `body`, смешение namespace без объявления.
- Файлы с внешними сущностями или XXE (ожидается безопасный парсер; при сбое — ошибка парсинга).
- Очень большие файлы — ограничение `max_upload_file_size_mb` в настройках API при вызове `POST /documents/process`.

## Проверка вручную

```bash
# Из корня репозитория, при запущенных API + worker + инфраструктуре
python scripts/mvp_e2e_smoke.py --base-url http://localhost:8000
```

Требуется доступность LLM с теми же переменными окружения, что у воркера.
