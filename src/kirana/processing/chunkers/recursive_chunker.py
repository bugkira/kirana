import logging

import tiktoken

from kirana.processing.chunkers.validation import ChunkerParams
from kirana.processing.common.models import StructuredUnitInternal
from kirana.processing.exceptions import ChunkingError, ProcessingError

from .base import BaseChunker

logger = logging.getLogger(__name__)

# При split по сепаратору: если получилось ровно 2 части и вторая пустая — возвращаем первую с сепаратором
_SPLIT_TWO_PARTS_EMPTY_SECOND = 2

DEFAULT_SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    " ",
]  # Последний "" для разделения по символам


def get_default_tokenizer() -> tiktoken.Encoding | None:
    # Подходит для многих моделей OpenAI (gpt-3.5-turbo, gpt-4, text-embedding-ada-002)
    return tiktoken.get_encoding("cl100k_base")


class RecursiveCharacterTextSplitter(BaseChunker):
    def __init__(
        self,
        separators: list[str] | None = None,
        *,
        keep_separator: bool = True,
        chunk_size: int = 1000,  # В токенах
        chunk_overlap: int = 200,  # В токенах
        tokenizer: tiktoken.Encoding | None = None,
    ):
        # Валидация через Pydantic
        params = ChunkerParams(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._separators: list[str] = separators if separators is not None else DEFAULT_SEPARATORS
        self._keep_separator: bool = keep_separator  # Влияет на то, как мы обрабатываем разделители
        self._chunk_size: int = params.chunk_size
        self._chunk_overlap: int = params.chunk_overlap
        self._tokenizer: tiktoken.Encoding | None = (
            tokenizer if tokenizer is not None else get_default_tokenizer()
        )

        if self._tokenizer is None:
            msg = (
                "Не удалось инициализировать токенизатор для RecursiveCharacterTextSplitter. "
                "Передайте экземпляр tiktoken.Encoding или убедитесь, что 'cl100k_base' доступен."
            )
            raise ProcessingError(msg)

        logger.debug(
            "RecursiveCharacterTextSplitter инициализирован: size=%s, overlap=%s (токены), separators=%s, keep_separator=%s",
            self._chunk_size,
            self._chunk_overlap,
            self._separators,
            self._keep_separator,
        )

    def _length_function(self, text: str) -> int:
        """Возвращает длину текста в токенах."""
        if not self._tokenizer:  # Защита, хотя __init__ должен это проверять
            return len(text)
        return len(self._tokenizer.encode(text))

    def _split(self, text: str, separators: list[str]) -> list[str]:
        """Рекурсивно делит текст по списку сепараторов, не контролируя
        финальный размер."""
        final_chunks: list[str] = []

        # Находим первый подходящий сепаратор
        current_separator: str | None = None
        for s in separators:
            if s in text:
                current_separator = s
                break

        if current_separator is None:  # Ни один из сепараторов не найден
            return [text]

        # Разделяем по найденному сепаратору
        parts = text.split(current_separator)
        if len(parts) == _SPLIT_TWO_PARTS_EMPTY_SECOND and parts[1] == "":
            return [parts[0] + current_separator]
        for part in parts[:-1]:
            part_to_process = part
            if self._keep_separator:
                part_to_process += current_separator

            final_chunks.extend(self._split(part_to_process, separators))
        final_chunks.extend(self._split(parts[-1], separators))
        # Если после всех разделений получился список пустых строк (маловероятно, но возможно),
        # а исходный текст был не пустой, вернем исходный текст.
        # Или лучше фильтровать пустые строки.
        return final_chunks

    def _compute_step_size(self) -> int:
        """Шаг скользящего окна; не меньше 1 во избежание бесконечного
        цикла."""
        step = self._chunk_size - self._chunk_overlap
        if step <= 0:
            logger.warning(
                "Размер шага (%s) <= 0. Используем шаг 1. Проверьте chunk_size (%s) и chunk_overlap (%s).",
                step,
                self._chunk_size,
                self._chunk_overlap,
            )
            return max(1, self._chunk_size // 2)
        return step

    def _create_chunks_from_tokens(self, text_parts: list[str]) -> list[str]:
        """Объединяет текстовые части, токенизирует и нарезает на чанки
        заданного размера с перекрытием, работая со списком токенов."""
        if not self._tokenizer:  # Должно быть проверено в __init__
            msg = "Токенизатор не инициализирован для _create_chunks_from_tokens."
            raise ProcessingError(msg)

        final_chunks: list[str] = []
        if not text_parts:
            return final_chunks

        # 1. Объединяем все текстовые части в один текст.
        # Способ объединения зависит от _keep_separator и природы сепараторов.
        # Если keep_separator=True, части уже содержат сепараторы.
        # Если keep_separator=False, нам, возможно, нужно вставлять пробел или
        # один из сепараторов между частями, если они не заканчиваются/начинаются им.
        # Для CharacterTextSplitter, обычно предполагается, что если keep_separator=False,
        # сепараторы удаляются и части просто конкатенируются.
        # Либо сепаратор - это "естественный" разделитель (пробел, \n)
        full_text = "".join(text_parts)  # Простейший способ
        if not full_text.strip():
            return []

        # 2. Токенизируем весь текст
        all_tokens: list[int] = self._tokenizer.encode(full_text)
        num_total_tokens = len(all_tokens)

        if num_total_tokens == 0:
            return []

        logger.debug("Общее количество токенов для чанкинга: %s", num_total_tokens)

        # 3. Итерируем скользящим окном
        start_token_index = 0
        step_size = self._compute_step_size()

        while start_token_index < num_total_tokens:
            end_token_index = min(start_token_index + self._chunk_size, num_total_tokens)
            current_tokens_slice = all_tokens[start_token_index:end_token_index]

            if not current_tokens_slice:  # На всякий случай
                break

            # Декодируем чанк токенов обратно в текст
            chunk_text = self._tokenizer.decode(current_tokens_slice)

            if chunk_text.strip():  # Добавляем только непустые чанки
                final_chunks.append(chunk_text)
                logger.debug(
                    "Создан чанк: start_token=%s, end_token=%s, длина=%s токенов, текст: '%s...'",
                    start_token_index,
                    end_token_index,
                    len(current_tokens_slice),
                    chunk_text[:70],
                )

            if end_token_index == num_total_tokens:  # Достигли конца
                break

            start_token_index += step_size

        return final_chunks

    def chunk(self, *, unit: StructuredUnitInternal, language: str | None = None) -> list[str]:  # noqa: ARG002 (base signature)
        """Разбивает текст структурной единицы на чанки."""
        if not unit.text_content or not unit.text_content.strip():
            logger.debug(
                "Юнит '%s' не содержит текста, пропускается.",
                unit.title or unit.internal_id,
            )
            return []

        if self._tokenizer is None:
            msg = "Токенизатор не доступен, невозможно выполнить чанкинг по токенам."
            raise ChunkingError(msg)

        text_to_split = unit.text_content
        try:
            # 1. Начальное рекурсивное разделение по сепараторам для получения "кусков"
            # Функция _split вернет список строк, разделенных семантически
            initial_splits = self._split(text_to_split, self._separators)

            if not initial_splits:  # Если после разделения ничего не осталось
                # Пробуем сделать чанк из всего текста юнита, если он не пустой
                if text_to_split.strip():
                    initial_splits = [text_to_split]
                else:
                    return []

            # 2. Финальная нарезка на чанки нужного размера в токенах с перекрытием
            final_chunks = self._create_chunks_from_tokens(initial_splits)

        except Exception as e:
            logger.exception(
                "Ошибка при чанкинге юнита '%s'",
                unit.title or unit.internal_id,
            )
            msg = f"Failed to chunk unit '{unit.title or unit.internal_id}': {e}"
            raise ChunkingError(
                msg,
                source_id=str(getattr(unit, "source_id", None))
                if getattr(unit, "source_id", None)
                else None,
            ) from e

        logger.info(
            "Для юнита '%s' создано %s чанков по стратегии RecursiveCharacterTextSplitter.",
            unit.title or unit.internal_id,
            len(final_chunks),
        )
        return final_chunks
