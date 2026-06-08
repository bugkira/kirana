from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from kirana.processing.exceptions import VectorizationError
from kirana.processing.vectorizers.qwen3_embedding_vectorizer import (
    Qwen3SentenceTransformerVectorizer,
    is_qwen3_embedding_model,
    known_qwen3_embedding_vector_size,
    qwen3_embedding_requires_cuda_only,
)
from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Qwen/Qwen3-Embedding-0.6B", True),
        ("Qwen/Qwen3-Embedding-4B", True),
        ("Qwen/Qwen3-Embedding-8B", True),
        ("/data/models/Qwen3-Embedding-0.6B", True),
        ("sentence-transformers/all-MiniLM-L6-v2", False),
        ("intfloat/multilingual-e5-large", False),
    ],
)
def test_is_qwen3_embedding_model(name: str, expected: bool) -> None:  # noqa: FBT001
    assert is_qwen3_embedding_model(name) is expected


@pytest.mark.parametrize(
    ("name", "heavy"),
    [
        ("Qwen/Qwen3-Embedding-4B", True),
        ("Qwen/Qwen3-Embedding-8B", True),
        ("Qwen/Qwen3-Embedding-0.6B", False),
        ("/models/Qwen3-Embedding-4B", True),
    ],
)
def test_qwen3_embedding_requires_cuda_only(name: str, heavy: bool) -> None:  # noqa: FBT001
    assert qwen3_embedding_requires_cuda_only(name) is heavy


@pytest.mark.parametrize(
    ("name", "dim"),
    [
        ("Qwen/Qwen3-Embedding-0.6B", 1024),
        ("Qwen/Qwen3-Embedding-4B", 2560),
        ("Qwen/Qwen3-Embedding-8B", 4096),
        ("/data/models/Qwen3-Embedding-4B", 2560),
        ("weird", None),
        ("", None),
    ],
)
def test_known_qwen3_embedding_vector_size(name: str, dim: int | None) -> None:
    assert known_qwen3_embedding_vector_size(name) == dim


@patch("sentence_transformers.SentenceTransformer")
def test_build_factory_selects_qwen_class(mock_st: MagicMock) -> None:
    mock_instance = MagicMock()
    mock_instance.get_embedding_dimension.return_value = 1024
    mock_st.return_value = mock_instance

    v = build_embedding_vectorizer(
        model_name_or_path="Qwen/Qwen3-Embedding-0.6B",
        device="cpu",
        batch_size=8,
        normalize_embeddings=True,
    )
    assert isinstance(v, Qwen3SentenceTransformerVectorizer)
    assert v.vector_size == 1024
    mock_st.assert_called_once()


@patch("sentence_transformers.SentenceTransformer")
def test_build_factory_selects_classic(mock_st: MagicMock) -> None:
    from kirana.processing.vectorizers.embedding_model import EmbeddingModelVectorizer

    with patch(
        "kirana.processing.vectorizers.vectorizer_factory.EmbeddingModelVectorizer",
        autospec=True,
    ) as mock_emb_cls:
        mock_emb_cls.return_value = MagicMock(spec=EmbeddingModelVectorizer)
        v = build_embedding_vectorizer(
            model_name_or_path="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=4,
            normalize_embeddings=True,
        )
        mock_emb_cls.assert_called_once()
        mock_st.assert_not_called()
        assert v is mock_emb_cls.return_value


@patch("kirana.processing.vectorizers.qwen3_embedding_vectorizer.torch.cuda.is_available", return_value=False)
def test_qwen3_4b_raises_without_cuda(mock_cuda: MagicMock) -> None:
    with pytest.raises(VectorizationError, match="CUDA"):
        Qwen3SentenceTransformerVectorizer(
            "Qwen/Qwen3-Embedding-4B",
            device=None,
            batch_size=2,
            normalize_embeddings=False,
        )


@patch("kirana.processing.vectorizers.qwen3_embedding_vectorizer.torch.cuda.is_available", return_value=True)
def test_qwen3_4b_raises_on_explicit_cpu(mock_cuda: MagicMock) -> None:
    with pytest.raises(VectorizationError, match="только на CUDA"):
        Qwen3SentenceTransformerVectorizer(
            "Qwen/Qwen3-Embedding-4B",
            device="cpu",
            batch_size=2,
            normalize_embeddings=False,
        )


@patch("sentence_transformers.SentenceTransformer")
@pytest.mark.asyncio()
async def test_qwen3_vectorize_query_vs_passage(mock_st: MagicMock) -> None:
    model = MagicMock()

    def encode_side_effect(sentences: list[str], **kwargs: object) -> np.ndarray:
        dim = 4
        n = len(sentences)
        base = np.arange(n * dim, dtype=np.float32).reshape(n, dim)
        if kwargs.get("prompt_name") == "query":
            return base + 100.0
        return base

    model.encode.side_effect = encode_side_effect
    model.get_embedding_dimension.return_value = 4
    mock_st.return_value = model

    v = Qwen3SentenceTransformerVectorizer(
        "Qwen/Qwen3-Embedding-0.6B",
        device="cpu",
        batch_size=2,
        normalize_embeddings=False,
    )

    items = [(0, "a"), (1, "b")]
    out_q = await v.vectorize(items_to_vectorize=items, text_type="query")
    assert len(out_q) == 2
    first_call_kw = model.encode.call_args_list[0].kwargs
    assert first_call_kw.get("prompt_name") == "query"

    model.encode.reset_mock()
    out_p = await v.vectorize(items_to_vectorize=items, text_type="passage")
    second_kw = model.encode.call_args_list[0].kwargs
    assert "prompt_name" not in second_kw or second_kw.get("prompt_name") is None
    assert out_q[0] != out_p[0]
