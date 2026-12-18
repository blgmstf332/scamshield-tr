"""V4-lite checkpoint'leri için tahminci (V3 predict_text ile aynı çıktı biçimi).

Checkpoint klasörü (Colab eğitim çıktısı) şunları içermeli:
    config.json, tokenizer dosyaları, model.safetensors
    v4lite_config.json  -> {"max_length": 128, "temperature": 1.0, "normalizer": "normalize_v4"}
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from training.v4lite.common import CLASSES, encode_head_tail, normalize_v4


@lru_cache(maxsize=2)
def _load(model_dir: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Model klasörü yok: {path}")
    cfg_path = path / "v4lite_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
    labels = {i: n.lower() for i, n in model.config.id2label.items()}
    if labels != dict(enumerate(CLASSES)):
        raise ValueError(f"Model sınıfları uyuşmuyor: {labels}")
    return tok, model, device, int(cfg.get("max_length", 128)), float(cfg.get("temperature", 1.0))


def make_predictor(model_dir: str, temperature: float | None = None):
    import torch

    def predict(text: str) -> dict:
        tok, model, device, max_len, temp = _load(str(model_dir))
        t = temperature if temperature is not None else temp
        norm = normalize_v4(text)
        if not norm:
            raise ValueError("Metin boş olamaz.")
        ids = torch.tensor([encode_head_tail(tok, [norm], max_len)[0]], device=device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float()[0] / t
            probs = torch.softmax(logits, -1).tolist()
        scores = dict(zip(CLASSES, probs))
        label = max(scores, key=scores.get)
        return {"label": label, "label_id": CLASSES.index(label),
                "model_version": f"BERTURK_V4LITE:{Path(model_dir).name}",
                "class_probabilities": scores, "logits": (logits * t).tolist()}

    return predict
