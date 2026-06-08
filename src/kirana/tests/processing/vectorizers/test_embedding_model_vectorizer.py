# tests/processing/vectorizers/test_embedding_model_vectorizer.py

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
import torch

from kirana.processing.exceptions import VectorizationError
from kirana.processing.vectorizers.embedding_model import (
    EmbeddingModelVectorizer,
)

if TYPE_CHECKING:
    from kirana.processing.vectorizers.base import VectorizableItem

# --- Моки для Transformers ---


@pytest.fixture()
def mock_hf_tokenizer_instance():  # Переименовал для ясности - это инстанс токенизатора
    """Мокает экземпляр токенизатора, возвращаемый AutoTokenizer.from_pretrained()."""
    tokenizer_instance_mock = MagicMock()
    tokenizer_instance_mock.model_max_length = 512

    # __call__ должен возвращать объект, у которого есть метод .to()
    def fake_tokenize_call(texts, padding, truncation, return_tensors, max_length):
        batch_size = len(texts)
        seq_len = 5  # Для простоты

        # Создаем мок для BatchEncoding, у которого есть метод .to()
        batch_encoding_mock = MagicMock()
        batch_encoding_mock.data = {  # Сохраняем данные словаря внутри .data
            "input_ids": torch.randint(0, 1000, (batch_size, seq_len), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, seq_len), dtype=torch.long),
        }
        # Метод .to() должен вернуть сам объект или новый мок с теми же данными
        batch_encoding_mock.to.return_value = batch_encoding_mock  # .to(device) возвращает себя

        # Добавляем возможность обращаться к данным как к словарю (если модель использует **encoded_input)
        # или как к атрибутам (если модель использует encoded_input.input_ids)
        def getitem_side_effect(key):
            return batch_encoding_mock.data[key]

        batch_encoding_mock.__getitem__.side_effect = getitem_side_effect

        return batch_encoding_mock

    tokenizer_instance_mock.side_effect = fake_tokenize_call  # Мок для __call__
    return tokenizer_instance_mock


@pytest.fixture()
def mock_hf_model_instance():  # Переименовал - это инстанс модели
    """Мокает экземпляр модели, возвращаемый AutoModel.from_pretrained()."""
    model_instance_mock = MagicMock()

    model_config_mock = MagicMock()
    model_config_mock.hidden_size = 768
    type(model_instance_mock).config = model_config_mock  # Назначаем мок конфига как атрибут

    model_instance_mock.eval = MagicMock()
    model_instance_mock.to = MagicMock(
        return_value=model_instance_mock
    )  # .to(device) возвращает себя

    # Мокаем выход __call__ (или forward) модели
    def fake_model_call_output(**kwargs):  # Принимает результат encoded_input
        input_ids = kwargs["input_ids"]
        batch_size, seq_len = input_ids.shape
        token_embeddings = torch.randn(batch_size, seq_len, model_config_mock.hidden_size)
        return (token_embeddings,)  # Возвращаем кортеж

    model_instance_mock.side_effect = fake_model_call_output  # Мок для __call__
    return model_instance_mock


# --- Тесты Векторизатора ---


@patch("kirana.processing.vectorizers.embedding_model.AutoTokenizer.from_pretrained")
@patch("kirana.processing.vectorizers.embedding_model.AutoModel.from_pretrained")
def test_vectorizer_initialization(
    mock_auto_model_from_pretrained: MagicMock,  # Имя аргумента совпадает с декорированным
    mock_auto_tokenizer_from_pretrained: MagicMock,
    mock_hf_tokenizer_instance: MagicMock,  # Фикстура экземпляра
    mock_hf_model_instance: MagicMock,  # Фикстура экземпляра
) -> None:
    """Тест успешной инициализации векторизатора."""
    mock_auto_tokenizer_from_pretrained.return_value = mock_hf_tokenizer_instance
    mock_auto_model_from_pretrained.return_value = mock_hf_model_instance

    vectorizer = EmbeddingModelVectorizer(model_name_or_path="mock_model")
    assert vectorizer.model_name == "mock_model"
    # Теперь vectorizer.model это mock_hf_model_instance, у которого есть .config.hidden_size
    assert vectorizer.vector_size == mock_hf_model_instance.config.hidden_size  # ИСПРАВЛЕНО
    # Проверяем вызов с учетом дополнительных параметров
    mock_auto_tokenizer_from_pretrained.assert_called_once()
    assert mock_auto_tokenizer_from_pretrained.call_args[0][0] == "mock_model"
    mock_auto_model_from_pretrained.assert_called_once()
    assert mock_auto_model_from_pretrained.call_args[0][0] == "mock_model"
    mock_hf_model_instance.to.assert_called()
    mock_hf_model_instance.eval.assert_called_once()


@patch("kirana.processing.vectorizers.embedding_model.AutoTokenizer.from_pretrained")
@patch("kirana.processing.vectorizers.embedding_model.AutoModel.from_pretrained")
def test_vectorizer_initialization_failure(
    mock_auto_model_from_pretrained: MagicMock,
    mock_auto_tokenizer_from_pretrained: MagicMock,
    mock_hf_tokenizer_instance: MagicMock,  # Фикстура для токенизатора
) -> None:
    """Тест: ошибка инициализации, если модель не загружается."""
    mock_auto_model_from_pretrained.side_effect = RuntimeError(
        "Failed to load model"
    )  # Более специфичная ошибка
    mock_auto_tokenizer_from_pretrained.return_value = mock_hf_tokenizer_instance

    with pytest.raises(VectorizationError, match="Не удалось загрузить модель или токенизатор"):
        EmbeddingModelVectorizer(model_name_or_path="failing_model")


@pytest.mark.asyncio()
@patch("kirana.processing.vectorizers.embedding_model.AutoTokenizer.from_pretrained")
@patch("kirana.processing.vectorizers.embedding_model.AutoModel.from_pretrained")
async def test_vectorize_empty_list(
    mock_auto_model_from_pretrained: MagicMock,
    mock_auto_tokenizer_from_pretrained: MagicMock,
    mock_hf_tokenizer_instance: MagicMock,  # Нужны, чтобы инициализация прошла
    mock_hf_model_instance: MagicMock,
) -> None:
    """Тест: векторизация пустого списка возвращает пустой словарь."""
    mock_auto_tokenizer_from_pretrained.return_value = mock_hf_tokenizer_instance
    mock_auto_model_from_pretrained.return_value = mock_hf_model_instance
    vectorizer = EmbeddingModelVectorizer()
    result = await vectorizer.vectorize(items_to_vectorize=[])
    assert result == {}


@pytest.mark.asyncio()
@patch("kirana.processing.vectorizers.embedding_model.AutoTokenizer.from_pretrained")
@patch("kirana.processing.vectorizers.embedding_model.AutoModel.from_pretrained")
async def test_vectorize_single_item(
    mock_auto_model_from_pretrained: MagicMock,
    mock_auto_tokenizer_from_pretrained: MagicMock,
) -> None:
    """Тест векторизации одного элемента."""
    # --- Начало настройки моков для from_pretrained ---
    mock_tokenizer_instance_for_test = MagicMock(spec=True)
    mock_tokenizer_instance_for_test.model_max_length = 512
    mock_auto_tokenizer_from_pretrained.return_value = mock_tokenizer_instance_for_test

    mock_model_instance_for_test = MagicMock(spec=True)
    mock_model_config = MagicMock()
    mock_model_config.hidden_size = 128
    type(mock_model_instance_for_test).config = mock_model_config
    mock_model_instance_for_test.eval = MagicMock()
    mock_model_instance_for_test.to = MagicMock(return_value=mock_model_instance_for_test)
    mock_auto_model_from_pretrained.return_value = mock_model_instance_for_test
    # --- Конец настройки моков для from_pretrained ---

    vectorizer = EmbeddingModelVectorizer(
        model_name_or_path="test_model", normalize_embeddings=False
    )

    item_id: VectorizableItem = "id1"
    text = "Это тестовый текст."
    items_to_vectorize: list[tuple[VectorizableItem, str]] = [(item_id, text)]

    # --- Настройка поведения моков для конкретного вызова ---
    # Мок токенизатора (__call__):
    # Данные, которые вернет токенизатор, это уже почти BatchEncoding,
    # но нам нужен метод .to() у возвращаемого объекта.
    fake_batch_encoding_data = {
        "input_ids": torch.tensor([[101, 200, 300, 400, 102]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long),
    }

    # Создаем мок для объекта, который будет возвращен токенизатором.
    # УБИРАЕМ spec=True здесь, чтобы можно было гибко добавлять атрибуты,
    # или нужно будет мокать _map_attr_to_dict, etc.
    # Но лучше - сделаем объект, который наследует от dict и имеет метод .to
    class MockBatchEncoding(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Для поддержки обращения как к атрибутам (если такое есть в transformers)
            for key, value in self.items():
                if not hasattr(self, key):  # Не перезаписывать существующие методы
                    setattr(self, key, value)

        def to(self, device):
            # Имитируем перенос тензоров на устройство, возвращаем себя для простоты
            # В реальном BatchEncoding тензоры бы изменились.
            # Для мока достаточно, чтобы .to() был и вернул объект, который пойдет в модель.
            return self

    mocked_tokenizer_output = MockBatchEncoding(fake_batch_encoding_data)

    mock_tokenizer_instance_for_test.return_value = mocked_tokenizer_output

    # Мок модели (__call__):
    hidden_size = vectorizer.vector_size  # 128
    fake_token_embeddings = torch.ones(1, 5, hidden_size) * 0.5
    mock_model_instance_for_test.return_value = (fake_token_embeddings,)

    result_dict = await vectorizer.vectorize(
        items_to_vectorize=items_to_vectorize, text_type="passage"
    )

    assert item_id in result_dict
    assert len(result_dict[item_id]) == hidden_size
    expected_vector = [0.5] * hidden_size
    for val_res, val_exp in zip(result_dict[item_id], expected_vector, strict=False):
        assert abs(val_res - val_exp) < 1e-6

    mock_tokenizer_instance_for_test.assert_called_once_with(
        [vectorizer._passage_prefix + text],
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=mock_tokenizer_instance_for_test.model_max_length,
    )
    # Модель вызывается с **распакованным BatchEncoding (kwargs)
    # Поскольку MockBatchEncoding это dict, он корректно распакуется
    mock_model_instance_for_test.assert_called_once_with(**fake_batch_encoding_data)


@pytest.mark.asyncio()
@patch("kirana.processing.vectorizers.embedding_model.AutoTokenizer.from_pretrained")
@patch("kirana.processing.vectorizers.embedding_model.AutoModel.from_pretrained")
async def test_vectorize_batching(
    mock_auto_model_from_pretrained: MagicMock,
    mock_auto_tokenizer_from_pretrained: MagicMock,
) -> None:
    """Тест: векторизация батча корректно обрабатывает несколько текстов."""
    # --- Начало настройки моков ---
    mock_tokenizer_instance_for_test = MagicMock()
    mock_tokenizer_instance_for_test.model_max_length = 512
    mock_auto_tokenizer_from_pretrained.return_value = mock_tokenizer_instance_for_test

    mock_model_instance_for_test = MagicMock()
    mock_model_config = MagicMock()
    mock_model_config.hidden_size = 64  # Другой размер для этого теста
    type(mock_model_instance_for_test).config = mock_model_config
    mock_model_instance_for_test.eval = MagicMock()
    mock_model_instance_for_test.to = MagicMock(return_value=mock_model_instance_for_test)
    mock_auto_model_from_pretrained.return_value = mock_model_instance_for_test
    # --- Конец настройки моков ---

    vectorizer = EmbeddingModelVectorizer(batch_size=2, normalize_embeddings=True)

    items = [(0, "Текст 1"), (1, "Длинный текст 2"), (2, "Текст 3")]

    # Настраиваем __call__ моков токенизатора и модели на несколько вызовов (side_effect)
    def create_batch_encoding_mock(num_texts: int, seq_len: int = 5):
        be_mock = MagicMock()
        be_mock.data = {
            "input_ids": torch.randint(0, 100, (num_texts, seq_len), dtype=torch.long),
            "attention_mask": torch.ones((num_texts, seq_len), dtype=torch.long),
        }
        be_mock.to.return_value = be_mock

        def getitem_side_effect(key):
            return be_mock.data[key]

        be_mock.__getitem__.side_effect = getitem_side_effect
        return be_mock

    mock_tokenizer_instance_for_test.side_effect = [
        create_batch_encoding_mock(2),  # Для первого батча из 2х
        create_batch_encoding_mock(1),  # Для второго батча из 1го
    ]

    hidden_size = vectorizer.vector_size  # 64
    mock_model_instance_for_test.side_effect = [
        (torch.rand(2, 5, hidden_size),),  # Выход для первого батча
        (torch.rand(1, 5, hidden_size),),  # Выход для второго батча
    ]

    result_dict = await vectorizer.vectorize(items_to_vectorize=items)

    assert len(result_dict) == 3
    for i in range(3):
        assert i in result_dict
        assert len(result_dict[i]) == hidden_size
        norm_sq = sum(x * x for x in result_dict[i])
        assert 0.99 < norm_sq < 1.01, f"Нормализация не удалась для элемента {i}"

    assert mock_tokenizer_instance_for_test.call_count == 2
    assert mock_model_instance_for_test.call_count == 2
