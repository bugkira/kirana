# Parsers модуль

Парсеры документов различных форматов.

## Обзор

Модуль содержит парсеры для извлечения структуры и текста из документов различных форматов.

## Реализованные парсеры

### FB2 Parser ✅

**Файл:** `processing/parsers/fb2_parser.py`

**Функциональность:**
- Парсинг FB2 (FictionBook) документов
- Извлечение метаданных (название, автор, серия)
- Извлечение иерархической структуры (части, главы, разделы)
- Извлечение текста с сохранением иерархии

**Использование:**
```python
from src.kirana.processing.parsers.fb2_parser import FB2Parser

parser = FB2Parser()
units = await parser.parse(filepath="/path/to/book.fb2")
```

**Тесты:**
- `tests/processing/parsers/test_fb2_parser.py`

## Запланированные парсеры

### PDF Parser 🔄

**Статус:** В разработке

**Планируемая реализация:**
- Использование `pypdf` или `pdfplumber`
- Извлечение текста и структуры
- Поддержка метаданных

**Документация:** `pdf_parser.md`

### DOCX Parser 🔄

**Статус:** В разработке

**Планируемая реализация:**
- Использование `python-docx`
- Извлечение текста и структуры
- Поддержка стилей и форматирования

**Документация:** `docx_parser.md`

### HTML Parser 🔄

**Статус:** В разработке

**Планируемая реализация:**
- Использование `beautifulsoup4`
- Извлечение текста и структуры
- Поддержка HTML тегов для структуры

**Документация:** `html_parser.md`

## Базовый класс

**Файл:** `processing/parsers/base.py`

**Интерфейс:**
```python
class BaseParser(ABC):
    @abstractmethod
    async def parse(self, filepath: str) -> list[StructuredUnitInternal]:
        """Парсит документ и возвращает список структурных единиц."""
        pass
```

Все парсеры должны реализовывать этот интерфейс.

## Интеграция в пайплайн

Парсеры используются в `processing/steps/parsing_step.py`:

```python
from src.kirana.processing.steps.parsing_step import parse_document_structure

units = await parse_document_structure(context=context)
```

Функция автоматически выбирает подходящий парсер на основе формата файла.

## Тестирование

Тесты находятся в `tests/processing/parsers/`:
- ✅ `test_fb2_parser.py` - тесты FB2 парсера

## Ссылки

- [Пайплайн обработки](../steps/README.md)
- [Парсинг шаг](../steps/README.md#2-парсинг)
