# NLI (Natural Language Inference) для проверки связности RAG-ответа с контекстом.
# architecture/data_processing/DONE_rag_postprocessing/rag_postprocessing_phase3_implementation.md §3.2

import logging
from typing import Any

from kirana.config.settings import settings

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

# Метки выхода NLI-модели (порядок может зависеть от модели; для mDeBERTa XNLI обычно entailment=0)
NLI_LABEL_ENTAILMENT = "entailment"
NLI_LABELS = ["entailment", "neutral", "contradiction"]
# Число классов в выходе модели (entailment, neutral, contradiction)
_NLI_NUM_CLASSES = 3

# Кэш: (model_name, device) -> wrapper, чтобы при смене device (например cpu после cuda) перезагрузить
_nli_model_cache: dict[tuple[str, str], Any] = {}


def load_nli_model(
    model_name: str,
    device: str | None = None,
) -> Any:
    """Ленивая загрузка NLI-модели (tokenizer + model).

    Возвращает объект с полями .tokenizer и .model (или pipeline).
    Устройство участвует в кэше: запрос cpu после загрузки на cuda
    приведёт к перезагрузке на CPU.
    """
    try:
        if device is None:
            env_dev = settings.rag_nli_device.strip().lower()
            if env_dev == "cpu":
                device = "cpu"
            elif env_dev == "cuda":
                device = "cuda"
            else:
                device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_key = (model_name, device)
        if cache_key in _nli_model_cache:
            return _nli_model_cache[cache_key]
        tokenizer = AutoTokenizer.from_pretrained(model_name)  # type: ignore[no-untyped-call]
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model = model.to(device)
        model.eval()
        wrapper = type(
            "NLIWrapper",
            (),
            {"tokenizer": tokenizer, "model": model, "device": device},
        )()
        _nli_model_cache[cache_key] = wrapper
        return _nli_model_cache[cache_key]
    except Exception:
        logger.exception("Не удалось загрузить NLI-модель %s", model_name)
        raise


def nli_check(
    premise: str,
    hypothesis: str,
    model: Any,
    threshold: float,
) -> tuple[str, float]:
    """Проверка пары (premise, hypothesis).

    Возвращает (метка, P(entailment)). Если P(entailment) >= threshold →
    "entailment", иначе "not_entailment".
    """
    try:
        tokenizer = model.tokenizer
        nli_model = model.model
        device = getattr(model, "device", "cpu")

        inputs = tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = nli_model(**inputs).logits[0]

        probs = torch.softmax(logits, dim=-1).tolist()
        # Предполагаем порядок [entailment, neutral, contradiction] (стандарт для XNLI/mDeBERTa)
        p_entailment = probs[0] if len(probs) >= _NLI_NUM_CLASSES else probs[0] if probs else 0.0

        label = NLI_LABEL_ENTAILMENT if p_entailment >= threshold else "not_entailment"
        return (label, float(p_entailment))
    except (RuntimeError, ValueError) as e:
        logger.warning("NLI check failed: %s", e)
        return ("not_entailment", 0.0)
