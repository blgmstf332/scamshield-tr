"""V4-lite ortak tanımlar: şema, etiket eşlemesi, metin normalleştirme.

Bu modül yalnızca V4-lite veri hazırlığı, eğitimi ve değerlendirmesi içindir.
Uygulamadaki V3 modeli (modules/berturk_v3.py) kendi preprocess_text
fonksiyonunu kullanmaya devam eder; burada yapılan değişiklikler V3'ü etkilemez.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.text_normalize_v4 import count_foreign_masks, normalize_v4  # noqa: E402,F401

DATA_DIR = ROOT / "data" / "v4lite"
RAW_DIR = DATA_DIR / "raw"

# Tarihsel 3 sınıflı sözleşme (uygulama API'si bunu bekliyor).
CLASSES = ("normal", "spam", "phishing")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
# Yeni taksonomi adları; "spam" sınıfı PROMOTION anlamında etiketlenir.
NEW_TAXONOMY = {"normal": "NORMAL", "spam": "PROMOTION", "phishing": "SCAM"}

# Handoff 4.4'teki 23 sütun + V4-lite için gereken birkaç ek sütun.
SCHEMA = [
    "ID", "TEXT", "LABEL", "LABEL_NAME", "DATA_ORIGIN", "SOURCE_NAME",
    "SOURCE_URL", "SOURCE_DATE", "LICENSE", "SCAM_TYPE", "MESSAGE_TYPE",
    "CHAR_COUNT", "WORD_COUNT", "HAS_URL", "HAS_PHONE", "HAS_EMAIL",
    "IS_MASKED", "IS_HARD_NEGATIVE", "IS_SHORT_PHISHING", "TEMPLATE_GROUP",
    "LABEL_CONFIDENCE", "VERIFICATION_STATUS", "NOTES",
    # ek sütunlar
    "LABEL_STR", "TEXT_NORM", "NORM_HASH", "MASK_COUNT", "SPLIT",
]

ORIGINS = {
    "REAL_ORIGINAL_TR", "REPORTED_REAL_TR", "OFFICIAL_TEMPLATE_TR",
    "TRANSLATED_TR", "SYNTHETIC_TR", "UNVERIFIED_TR",
}

_LABEL_ALIASES = {
    "normal": {"0", "normal", "ham", "legitimate", "legit", "meşru", "mesru"},
    "spam": {"1", "spam", "promotion", "promo", "reklam", "ticari"},
    "phishing": {"2", "phishing", "scam", "fraud", "smishing", "dolandırıcılık",
                 "dolandiricilik", "oltalama"},
}


def map_label(value) -> str | None:
    """Kaynak etiketini normal/spam/phishing'e çevirir.

    UNCERTAIN, boş veya bilinmeyen değerler için None döner: bu kayıtlar
    eğitime girmez, inceleme kuyruğuna yazılır.
    """
    if value is None:
        return None
    key = str(value).strip().lower()
    if key.endswith(".0"):
        key = key[:-2]
    for name, aliases in _LABEL_ALIASES.items():
        if key in aliases:
            return name
    return None


_TR_FOLD = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")


def template_key(text_norm: str) -> str:
    """Şablon anahtarı: harf katlama, rakam -> 0, noktalama atılır.

    Aynı şablonun farklı tutar/kod/tarih varyantları aynı anahtara düşer.
    """
    t = text_norm.lower().translate(_TR_FOLD)
    t = re.sub(r"\d+(?:[.,]\d+)*", "0", t)
    t = re.sub(r"[^\w\[\]\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_features(raw: str, norm: str) -> dict:
    return {
        "CHAR_COUNT": len(raw),
        "WORD_COUNT": len(raw.split()),
        "HAS_URL": int("[URL]" in norm),
        "HAS_PHONE": int("[PHONE]" in norm),
        "HAS_EMAIL": int("[EMAIL]" in norm),
        "MASK_COUNT": count_foreign_masks(raw),
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_head_tail(tok, texts, max_length: int, head_ratio: float = 0.67):
    """Uzun metinde baştan ve sondan token alır (e-postalarda imza/CTA sonda olabilir)."""
    ids_list = []
    budget = max_length - 2
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) > budget:
            head = int(budget * head_ratio)
            ids = ids[:head] + ids[-(budget - head):]
        ids_list.append([tok.cls_token_id] + ids + [tok.sep_token_id])
    return ids_list
