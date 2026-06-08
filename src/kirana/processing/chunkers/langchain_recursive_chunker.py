# src/kirana/processing/chunkers/langchain_recursive_chunker.py

import logging

try:
    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter as LangChainRecursiveSplitter,
    )
except ImportError:
    # Fallback для старых версий langchain: импортируем модуль и берём атрибут.
    import langchain.text_splitter as _lc_text_splitter

    LangChainRecursiveSplitter = _lc_text_splitter.RecursiveCharacterTextSplitter  # type: ignore[misc]

from kirana.processing.chunkers.base import BaseChunker
from kirana.processing.chunkers.validation import ChunkerParams
from kirana.processing.common.models import StructuredUnitInternal
from kirana.processing.exceptions import ChunkingError

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    " ",
]


class RecursiveCharacterTextSplitter(BaseChunker):
    """Адаптер для LangChain RecursiveCharacterTextSplitter. Сохраняет
    интерфейс BaseChunker, но использует LangChain под капотом.

    Примечание: LangChain RecursiveCharacterTextSplitter работает с
    символами, а не токенами. Если нужна токен-базированная логика,
    используйте TokenTextSplitter.
    """

    def __init__(
        self,
        separators: list[str] | None = None,
        *,
        keep_separator: bool = True,
        chunk_size: int = 1000,  # В символах (не токенах)
        chunk_overlap: int = 200,  # В символах (не токенах)
        tokenizer: object | None = None,  # Игнорируется, т.к. LangChain работает с символами
    ):
        # Валидация через Pydantic
        params = ChunkerParams(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        self._separators = separators if separators is not None else DEFAULT_SEPARATORS
        self._keep_separator = keep_separator
        self._chunk_size = params.chunk_size
        self._chunk_overlap = params.chunk_overlap

        # Инициализируем LangChain splitter
        self._langchain_splitter = LangChainRecursiveSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=self._separators,
            keep_separator=keep_separator,
        )

        if tokenizer is not None:
            logger.warning(
                "Параметр tokenizer игнорируется в RecursiveCharacterTextSplitter. "
                "LangChain версия работает с символами, а не токенами. "
                "Для токен-базированного сплиттинга используйте TokenTextSplitter.",
            )

        logger.debug(
            "RecursiveCharacterTextSplitter (LangChain) инициализирован: "
            "size=%s, overlap=%s (символы), separators=%s, keep_separator=%s",
            self._chunk_size,
            self._chunk_overlap,
            self._separators,
            self._keep_separator,
        )

    def chunk(self, *, unit: StructuredUnitInternal, language: str | None = None) -> list[str]:  # noqa: ARG002 (base signature)
        """Разбивает текст структурной единицы на чанки."""
        if not unit.text_content or not unit.text_content.strip():
            logger.debug(
                "Юнит '%s' не содержит текста, пропускается.",
                unit.title or unit.internal_id,
            )
            return []

        text_to_split = unit.text_content

        try:
            # Используем LangChain splitter
            text_chunks = self._langchain_splitter.split_text(text_to_split)

        except Exception as e:
            logger.exception("Ошибка при чанкинге юнита '%s'", unit.title or unit.internal_id)
            msg = f"Failed to chunk unit '{unit.title or unit.internal_id}': {e}"
            raise ChunkingError(
                msg,
                source_id=None,
            ) from e

        logger.info(
            "Для юнита '%s' создано %s чанков по стратегии RecursiveCharacterTextSplitter (LangChain).",
            unit.title or unit.internal_id,
            len(text_chunks),
        )
        return text_chunks
