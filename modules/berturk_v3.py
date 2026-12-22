
import json
import math
import os
import re
from pathlib import Path
from functools import lru_cache

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


# Model ayarlari

MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "berturk_v3_optimized"
)

MODEL_VERSION = "BERTURK_V3_OPTIMIZED"

# 18.12.2026 karari: decision_config.json icindeki 1.25 phishing carpani
# varsayilan olarak UYGULANMAZ (handoff 6.8 / 8.2). Model ham argmax ile
# karar verir. Eski davranisi karsilastirma icin acmak gerekirse:
#   SCAMSHIELD_USE_PHISHING_MULTIPLIER=1
USE_PHISHING_MULTIPLIER = (
    os.getenv("SCAMSHIELD_USE_PHISHING_MULTIPLIER", "").strip().lower()
    in {"1", "true", "yes", "on"}
)

# Sıcaklık ölçekleme (temperature scaling). Dosya training/v4lite/calibrate_v3.py
# ile üretilir ve git'te tutulur. Etiketi (argmax) DEĞİŞTİRMEZ; yalnız skorları
# yumuşatır/keskinleştirir. Kapatmak için: SCAMSHIELD_DISABLE_CALIBRATION=1
CALIBRATION_PATH = Path(__file__).resolve().parent / "calibration" / "berturk_v3.json"
USE_CALIBRATION = (
    os.getenv("SCAMSHIELD_DISABLE_CALIBRATION", "").strip().lower()
    not in {"1", "true", "yes", "on"}
)


@lru_cache(maxsize=1)
def load_temperature() -> float:
    if not USE_CALIBRATION or not CALIBRATION_PATH.is_file():
        return 1.0
    try:
        value = float(json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))["temperature"])
    except (OSError, ValueError, KeyError, TypeError):
        return 1.0
    return value if math.isfinite(value) and 0.05 <= value <= 20 else 1.0


LABELS = {
    0: "normal",
    1: "spam",
    2: "phishing",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 1. Egitimde kullanilan metin on isleme

def preprocess_text(text: str) -> str:

    text = re.sub(
        r"(?i)\b(?:https?://|hxxps?://|www\.)[^\s<>]+",
        " [URL] ",
        text,
    )

    text = re.sub(
        r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        " [EMAIL] ",
        text,
    )

    text = re.sub(
        r"(?i)\bTR(?:[\s-]*\d){24}\b",
        " [IBAN] ",
        text,
    )

    text = re.sub(
        r"(?<!\w)(?:(?:\+90|0090|0)[\s.-]*)?"
        r"5\d{2}[\s.-]*\d{3}[\s.-]*\d{2}[\s.-]*\d{2}(?!\w)",
        " [PHONE] ",
        text,
    )

    text = re.sub(
        r"(?<!\d)\d{11,19}(?!\d)",
        " [IDENTIFIER] ",
        text,
    )

    text = re.sub(
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
        " [IP] ",
        text,
    )

    text = re.sub(
        r"(?i)((?:şifre|parola|password|pin)"
        r"\s*[:=]\s*)\S+",
        r"\1[SECRET]",
        text,
    )

    return re.sub(r"\s+", " ", text).strip()


# 2. Modeli yalnizca bir kez yukle

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Model klasoru bulunamadi: {MODEL_DIR}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    ).to(DEVICE)

    model.eval()

    with open(
        MODEL_DIR / "decision_config.json",
        encoding="utf-8",
    ) as file:

        config = json.load(file)

    multiplier = float(config["phishing_multiplier"])
    max_length = int(config["max_length"])

    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Gecersiz karar carpani.")

    if not USE_PHISHING_MULTIPLIER:
        # log(1.0) = 0 -> logit'lere ek bir kayma uygulanmaz.
        multiplier = 1.0

    expected_labels = {
        i: name.lower()
        for i, name in model.config.id2label.items()
    }

    if expected_labels != LABELS:
        raise ValueError("Model siniflari uyusmuyor.")

    return tokenizer, model, multiplier, max_length


# 3. Ana tahmin fonksiyonu

def predict_text(text: str) -> dict:

    if not isinstance(text, str):
        raise TypeError("Girdi metin olmalidir.")

    processed_text = preprocess_text(text)

    if not processed_text:
        raise ValueError("Metin bos olamaz.")

    tokenizer, model, multiplier, max_length = load_model()

    inputs = tokenizer(
        processed_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(DEVICE)

    with torch.inference_mode():

        logits = model(**inputs).logits.float()

        # Carpan kapaliysa (varsayilan) log(1.0) = 0 eklenir.
        logits[:, 2] += math.log(multiplier)

        temperature = load_temperature()

        probabilities = torch.softmax(
            logits / temperature, dim=-1
        )[0]

    predicted_id = int(probabilities.argmax().item())

    scores = {
        LABELS[i]: float(probabilities[i].item())
        for i in LABELS
    }

    version = (
        MODEL_VERSION
        if multiplier != 1.0
        else f"{MODEL_VERSION}_NO_MULTIPLIER"
    )
    if temperature != 1.0:
        version += "_CAL"

    return {
        "label": LABELS[predicted_id],
        "label_id": predicted_id,
        "model_version": version,
        "class_probabilities": scores,
        "calibrated": temperature != 1.0,
        "temperature": temperature,
    }
