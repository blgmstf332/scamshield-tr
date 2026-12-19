
"""ScamShield TR ortak analiz sistemi."""

import logging
import math
from collections.abc import Callable
from numbers import Real
from typing import Any


from modules.message_signals import detect_signals


CLASSES = ("normal", "spam", "phishing")
logger = logging.getLogger(__name__)

# Belirsizlik eşikleri. Challenge ve Bulwark test setine göre ayarlanmamıştır.
# 19.12.2026: kalibre V3 skorlarında (T=4.40) geliştirme verisinde seçildi:
# kapsam 0.89, karar verilenlerde hata 0.26, belirsizlerde 0.68.
# Kalibrasyon dosyası yoksa skorlar ~0.99 olur ve bu eşik pratikte devreye girmez.
MIN_TOP_PROBABILITY = 0.60
MIN_MARGIN = 0.20


def _empty_signals() -> dict[str, Any]:
    return {
        "version": None,
        "risk_level": "unknown",
        "signals": [],
        "urls": [],
        "is_promotional": False,
    }


def _safe_signals(text: str) -> dict[str, Any]:
    """Sinyal katmanı hata verirse analiz yine de devam eder."""
    try:
        return detect_signals(text)
    except Exception:
        logger.exception("Mesaj sinyalleri çıkarılamadı.")
        return _empty_signals()


def _red_flags(signals: dict[str, Any]) -> list[str]:
    """Bilgi düzeyi dışındaki sinyallerin başlıkları (geriye dönük uyum)."""
    return [
        item["title"]
        for item in signals.get("signals", [])
        if item.get("severity") != "info"
    ]


def _uncertainty(scores: dict[str, float]) -> tuple[bool, str | None]:
    ordered = sorted(scores.values(), reverse=True)
    top, second = ordered[0], ordered[1]

    if top < MIN_TOP_PROBABILITY:
        return True, "Modelin en yüksek skoru düşük."

    if top - second < MIN_MARGIN:
        return True, "İki sınıfın skorları birbirine çok yakın."

    return False, None


FINAL_VERDICTS = (
    "high_risk", "phishing", "uncertain", "caution", "spam",
    "promotion_likely", "normal",
)


def _final_verdict(
    label: str,
    signal_risk: str | None,
    is_uncertain: bool,
    is_promotional: bool = False,
) -> str:
    """Kullanıcıya gösterilecek genel değerlendirme.

    Model etiketi (`label`) DEĞİŞTİRİLMEZ ve ayrıca raporlanır. Bu alan,
    model ile davranış sinyallerini birlikte özetleyen ekran sonucudur.
    Öncelik: yüksek riskli talep > model phishing > belirsiz > orta sinyal
    > spam > ticari ifade içeren "normal" > normal.
    """
    if signal_risk == "high":
        return "high_risk"
    if label == "phishing":
        return "phishing"
    if is_uncertain:
        return "uncertain"
    if signal_risk == "medium":
        return "caution"
    if label == "spam":
        return "spam"
    if is_promotional:
        # Model kampanya mesajlarını sık sık Normal sanıyor (120 dev setinde
        # 40 promosyonun 25'i). Etiket değişmez; ekranda ticari içerik
        # olabileceği gösterilir.
        return "promotion_likely"
    return "normal"


def _error(
    message: str,
    signals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Standart hata yanıtı oluşturur."""
    signals = signals or _empty_signals()
    return {
        "status": "error",
        "message": message,
        "label": None,
        "class_probabilities": None,
        "red_flags": _red_flags(signals),
        "signals": signals,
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
        "calibrated": raw.get("calibrated") is True,
    }


def analyze_text(
    text: str,
    predictor: Callable[[str], dict[str, Any]] | None = None,
    *,
    channel: str = "text",
    enable_email_expert: bool = False,
) -> dict[str, Any]:
    """Metin, OCR ve Whisper için ortak analiz fonksiyonu.

    `channel` yalnızca sonuçta raporlanır. `enable_email_expert` geriye dönük
    uyumluluk için kabul edilir ancak UYGULANMAZ: Hybrid V1 / Multi-B e-posta
    uzmanı 120 mesajlık dev setinde BERTurk'ten kötü sonuç vermiş ve doğru
    Spam kararlarını Normal'e çevirmiştir (handoff 6.7, 8.2). Model kararını
    veto eden bir katman bu sürümde kullanılmaz.
    """

    if not isinstance(text, str):
        raise TypeError("Analiz girdisi metin olmalıdır.")

    cleaned_text = text.strip()

    if not cleaned_text:
        return _error("Analiz edilecek metin boş.")

    # Davranış ve bağlantı sinyalleri modelden bağımsız çıkarılır.
    signals = _safe_signals(cleaned_text)

    # BERTurk henüz bağlanmadıysa
    if predictor is None:
        return {
            "status": "model_pending",
            "message": "Metin hazır. BERTurk modeli henüz bağlı değil.",
            "text": cleaned_text,
            "label": None,
            "class_probabilities": None,
            "red_flags": _red_flags(signals),
            "signals": signals,
        }

    # Model hazır olduğunda tahmin gerçekleştirilir
    try:
        prediction = _check_prediction(
            predictor(cleaned_text)
        )

    except FileNotFoundError:
        logger.error("Model dosyaları bulunamadı.")
        return _error(
            "Model dosyaları bulunamadı. "
            "models/berturk_v3_optimized klasörünü kontrol edin.",
            signals,
        )

    except (TypeError, ValueError):
        return _error("Model çıktısı beklenen biçimde değil.", signals)

    except Exception:
        logger.exception("Model tahmini sırasında hata oluştu.")
        return _error("Model çalıştırılırken hata oluştu.", signals)

    scores = prediction["class_probabilities"]
    is_uncertain, uncertainty_reason = _uncertainty(scores)

    # Model "spam/ticari" dedi ama metinde hiçbir ticari/kampanya ifadesi
    # yok: eğitim verisindeki kaynak kısayolları (ör. "B002" gönderici
    # kodu, kurumsal SMS kalıbı) nedeniyle işlem bildirimleri spam
    # sanılabiliyor. Etiket değişmez; sonuç kararsız olarak işaretlenir.
    if (
        prediction["label"] == "spam"
        and not signals.get("is_promotional")
        and signals.get("risk_level") in ("none", "low")
    ):
        is_uncertain = True
        uncertainty_reason = (
            "Model ticari mesaj dedi, ancak metinde kampanya veya "
            "reklam ifadesi bulunamadı"
            + (
                "; mesaj bir işlem bildirimi olabilir."
                if signals.get("is_transaction_notice")
                else "."
            )
        )

    # Model "normal" veya "spam" derken yüksek riskli davranış sinyali
    # varsa etiket DEĞİŞTİRİLMEZ; kullanıcıya ayrıca uyarı gösterilir.
    model_signal_conflict = (
        prediction["label"] != "phishing"
        and signals.get("risk_level") == "high"
    )

    return {
        "status": "success",
        "message": "Sınıflandırma tamamlandı.",
        "text": cleaned_text,
        "label": prediction["label"],
        "model_version": prediction["model_version"],
        "class_probabilities": scores,
        "probabilities_calibrated": prediction["calibrated"],
        "is_uncertain": is_uncertain,
        "uncertainty_reason": uncertainty_reason,
        "model_signal_conflict": model_signal_conflict,
        "final_verdict": _final_verdict(
            prediction["label"],
            signals.get("risk_level"),
            is_uncertain,
            bool(signals.get("is_promotional")),
        ),
        "red_flags": _red_flags(signals),
        "signals": signals,
        "channel": channel,
        "email_expert_used": False,
    }
