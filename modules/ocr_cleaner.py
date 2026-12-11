
import re
import unicodedata


def clean_ocr_text(text: str) -> str:

    if not isinstance(text, str):
        return ""

    # Unicode karakter normalizasyonu
    text = unicodedata.normalize("NFC", text)

    # Gorunmez karakterleri temizle
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)

    # WhatsApp mesaj yazma alanini temizle
    text = re.sub(
        r"(?im)^[^\n]{0,8}\bBir mesaj yaz[ıi]n\b[^\n]{0,8}$",
        "",
        text
    )

    # Duzenlendi etiketi ve yanindaki saat
    text = re.sub(
        r"\bD[üu]zenlendi\s+\d{1,2}:\d{2}\b",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Tek basina bulunan arayuz satirlari
    text = re.sub(
        r"(?im)^\s*(Bir mesaj yazın|"
        r"Mesaj yazın|Çevrimiçi|"
        r"Yazıyor\.{0,3}|Bugün|Dün)\s*$",
        "",
        text
    )

    # Mesaj basindaki OCR ikon kalintilari
    text = re.sub(r"(?m)^[©®✓✔☑]+\s*", "", text)

    # Noktadan sonra eksik bosluklari duzelt
    # URL ve e-posta adreslerinin bozulmamasi icin
    # yalnizca buyuk harfle baslayan cumlelerde uygula
    text = re.sub(
        r"(?<!\d)\.(?=[A-ZÇĞİÖŞÜ])",
        ". ",
        text
    )

    # Satir sonlarini ve fazla bosluklari duzenle
    text = re.sub(r"\s+", " ", text)

    return text.strip()
