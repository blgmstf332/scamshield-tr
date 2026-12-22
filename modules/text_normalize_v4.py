"""V4-lite metin normalleştirme (torch gerektirmez).

V4-lite modeli eğitimde ve uygulamada tahmin sırasında bu fonksiyonu AYNI
şekilde kullanmalıdır. V3 modeli bundan etkilenmez; o, modules/berturk_v3.py
içindeki preprocess_text ile çalışmaya devam eder.

V3'e göre farklar:
- Başka veri setlerinin maskeleme etiketleri (<URL>, <PHONE_NUMBER>,
  [URL_MASKED] ...) ortak yer tutuculara çevrilir. Aksi hâlde model "bu etiket
  varsa phishing" gibi kaynak kısayolu öğrenir.
- Operatör gönderici kodları (B001, B002 ...) ve Mersis numaraları sabit yer
  tutucuya çevrilir. V3 bu kodlara aşırı duyarlıydı.
- İçerik kaybını gösteren diğer maske etiketleri (<NAMED_ENTITY> ...) silinir;
  sayısı veri hazırlığında count_foreign_masks ile ölçülür ve inceleme kararı
  için kullanılır.
"""

from __future__ import annotations

import re
import unicodedata

# --- V3 ile aynı kalıplar (modules/berturk_v3.preprocess_text) -------------
_V3_RULES = [
    (re.compile(r"(?i)\b(?:https?://|hxxps?://|www\.)[^\s<>]+"), " [URL] "),
    (re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"), " [EMAIL] "),
    (re.compile(r"(?i)\bTR(?:[\s-]*\d){24}\b"), " [IBAN] "),
    (re.compile(r"(?<!\w)(?:(?:\+90|0090|0)[\s.-]*)?"
                r"5\d{2}[\s.-]*\d{3}[\s.-]*\d{2}[\s.-]*\d{2}(?!\w)"), " [PHONE] "),
    (re.compile(r"(?<!\d)\d{11,19}(?!\d)"), " [IDENTIFIER] "),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), " [IP] "),
    (re.compile(r"(?i)((?:şifre|parola|password|pin)\s*[:=]\s*)\S+"), r"\1[SECRET]"),
]

# --- V4-lite eklemeleri ------------------------------------------------------
FOREIGN_MASK = re.compile(
    r"<\s*(?!URL\b|PHONE_NUMBER\b|EMAIL_ADDRESS\b|IBAN_CODE\b)[A-Z][A-Z_]{2,}\s*>")
_FOREIGN_TAGS = [
    (re.compile(r"<\s*URL\s*>|\[URL_MASKED\]|\[LINK\]", re.I), " [URL] "),
    (re.compile(r"<\s*PHONE_NUMBER\s*>|\[PHONE_MASKED\]", re.I), " [PHONE] "),
    (re.compile(r"<\s*EMAIL_ADDRESS\s*>|\[EMAIL_MASKED\]", re.I), " [EMAIL] "),
    (re.compile(r"<\s*IBAN_CODE\s*>|\[IBAN_MASKED\]", re.I), " [IBAN] "),
    (re.compile(r"\bTR00(?:[\s.…-]*(?:\d|…|\.{3}))*"), " [IBAN] "),
    # İçerik kaybını gösteren diğer etiketler silinir: yalnız bir veri setinde
    # bulunan bir belirteç modele "kaynak" kısayolu öğretir. Sayıları veri
    # hazırlığında count_foreign_masks ile ham metinden ayrıca tutulur.
    (FOREIGN_MASK, " "),
]

_SENDER_CODE = re.compile(r"(?<![\w\[])B\s?0\d{2}(?![\w])")
_MERSIS = re.compile(r"(?i)\bmersis(?:\s*no)?\s*[:.]?\s*\[IDENTIFIER\]")


def normalize_v4(text: str) -> str:
    """V4-lite eğitim ve tahmininde ortak normalleştirme."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    for pattern, repl in _FOREIGN_TAGS:
        text = pattern.sub(repl, text)
    for pattern, repl in _V3_RULES:
        text = pattern.sub(repl, text)
    text = _SENDER_CODE.sub(" [GONDERICI_KODU] ", text)
    text = _MERSIS.sub(" [MERSIS] ", text)
    return re.sub(r"\s+", " ", text).strip()


def count_foreign_masks(text: str) -> int:
    """Ham metindeki içerik-kaybı maske etiketlerinin sayısı."""
    return len(FOREIGN_MASK.findall(text)) if isinstance(text, str) else 0
