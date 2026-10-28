
"""ScamShield TR ortak analiz sistemi."""

import logging
import math
from collections.abc import Callable
from numbers import Real
from typing import Any


CLASSES = ("normal", "spam", "phishing")
logger = logging.getLogger(__name__)


def _error(message: str) -> dict[str, Any]:
    """Standart hata yanıtı oluşturur."""
    return {
        "status": "error",
        "message": message,
        "label": None,
        "class_probabilities": None,
        "red_flags": [],
    }


def _check_prediction(raw: Any) -> dict[str, Any]:
    """BERTurk çıktısının doğru formatta olduğunu kontrol eder."""

    if not isinstance(raw, dict):
        raise ValueError("Model çıktısı sözlük olmalı.")

    label = raw.get("label")

    if not isinstance(label, str) or label not in CLASSES:
        raise ValueError("Geçersiz sınıf etiketi.")

    version = raw.get("model_version")

    if not isinstance(version, str) or not version.strip():
        raise ValueError("Model sürümü eksik.")

    values = raw.get("class_probabilities")

    if not isinstance(values, dict) or set(values) != set(CLASSES):
        raise ValueError("Üç sınıfın da skoru bulunmalı.")

    scores = {}

    for key in CLASSES:
        value = values[key]

        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Sınıf skorları sayı olmalı.")

        value = float(value)

        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Skorlar 0 ile 1 arasında olmalı.")

        scores[key] = value

    if abs(sum(scores.values()) - 1) > 0.02:
        raise ValueError("Skorların toplamı yaklaşık 1 olmalı.")

    if max(scores, key=scores.get) != label:
        raise ValueError("Etiket ve en yüksek skor uyuşmuyor.")

    return {
        "label": label,
        "model_version": version.strip(),
        "class_probabilities": scores,
    }


def analyze_text(
    text: str,
    predictor: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Metin, OCR ve Whisper için ortak analiz fonksiyonu."""

    if not isinstance(text, str):
        raise TypeError("Analiz girdisi metin olmalıdır.")

    cleaned_text = text.strip()

    if not cleaned_text:
        return _error("Analiz edilecek metin boş.")

    # BERTurk henüz bağlanmadıysa
    if predictor is None:
        return {
            "status": "model_pending",
            "message": "Metin hazır. BERTurk modeli henüz bağlı değil.",
            "text": cleaned_text,
            "label": None,
            "class_probabilities": None,
            "red_flags": [],
        }

    # Model hazır olduğunda tahmin gerçekleştirilir
    try:
        prediction = _check_prediction(
            predictor(cleaned_text)
        )

    except (TypeError, ValueError):
        return _error("Model çıktısı beklenen biçimde değil.")

    except Exception:
        logger.exception("Model tahmini sırasında hata oluştu.")
        return _error("Model çalıştırılırken hata oluştu.")

    return {
        "status": "success",
        "message": "Sınıflandırma tamamlandı.",
        "text": cleaned_text,
        "label": prediction["label"],
        "model_version": prediction["model_version"],
        "class_probabilities": prediction["class_probabilities"],
        "red_flags": [],
    }
