# src/kirana/processing/chunkers/langchain_token_chunker.py

import logging
import re

try:
    from langchain_text_splitters import TokenTextSplitter
except ImportError:
    # Fallback для старых версий langchain: импортируем модуль и берём атрибут.
    import langchain.text_splitter as _lc_text_splitter

    TokenTextSplitter = _lc_text_splitter.TokenTextSplitter  # type: ignore[misc]

from kirana.processing.chunkers.base import BaseChunker
from kirana.processing.chunkers.validation import ChunkerParams
from kirana.processing.common.models import StructuredUnitInternal
from kirana.processing.exceptions import ChunkingError

logger = logging.getLogger(__name__)


class TokenOverlapChunker(BaseChunker):
    """Адаптер для LangChain TokenTextSplitter. Сохраняет интерфейс
    BaseChunker, но использует LangChain под капотом.

    Примечание: LangChain TokenTextSplitter использует tiktoken по
    умолчанию. Для HuggingFace токенизаторов может потребоваться другой
    подход.
    """

    def __init__(
        self,
        tokenizer_name_or_path: str,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        *,
        normalize_whitespace: bool = True,
    ):
        # Валидация через Pydantic
        params = ChunkerParams(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        self.chunk_size = params.chunk_size
        self.chunk_overlap = params.chunk_overlap
        self.normalize_whitespace = normalize_whitespace
        self.tokenizer_name_or_path = tokenizer_name_or_path

        # Определяем encoding_name вне try-блока (безопасная операция)
        encoding_name = (
            tokenizer_name_or_path
            if tokenizer_name_or_path in ("cl100k_base", "p50k_base", "r50k_base")
            else "cl100k_base"
        )

        # Только потенциально проблемная операция в try
        try:
            self._langchain_splitter = TokenTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                encoding_name=encoding_name,
            )
        except Exception as e:
            logger.exception(
                "Не удалось инициализировать TokenTextSplitter: %s",
                tokenizer_name_or_path,
            )
            msg = f"Failed to initialize TokenTextSplitter: {tokenizer_name_or_path}"
            raise ChunkingError(msg) from e

        logger.info(
            "TokenTextSplitter (LangChain) успешно инициализирован с encoding '%s'.",
            encoding_name,
        )

    def chunk(self, *, unit: StructuredUnitInternal, language: str | None = None) -> list[str]:  # noqa: ARG002 (base signature)
        """Разбивает текст структурной единицы на чанки."""
        if not unit.text_content or not unit.text_content.strip():
            logger.debug(
                "Юнит '%s' не содержит текста, чанкинг пропущен.",
                unit.title or unit.internal_id,
            )
            return []

        # Inline нормализация текста (функция использовалась только здесь)
        text_to_chunk = unit.text_content
        if self.normalize_whitespace:
            text_to_chunk = re.sub(r"\s+", " ", text_to_chunk).strip()

        if not text_to_chunk:
            return []

        try:
            # Используем LangChain splitter
            text_chunks = self._langchain_splitter.split_text(text_to_chunk)

        except Exception as e:
            logger.exception("Ошибка при чанкинге юнита '%s'", unit.title or unit.internal_id)
            msg = f"Failed to chunk unit '{unit.title or unit.internal_id}': {e}"
            raise ChunkingError(
                msg,
                source_id=None,
            ) from e

        logger.debug(
            "Юнит '%s' разбит на %s чанков.",
            unit.title or unit.internal_id,
            len(text_chunks),
        )
        return text_chunks
