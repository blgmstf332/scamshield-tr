
from pathlib import Path

import pytesseract
from pytesseract import Output
from PIL import Image, ImageOps, ImageEnhance


# Windows Tesseract kurulum yolu
TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)


# Minimum kelime güven skoru
MIN_CONFIDENCE = 50.0


def extract_text_from_image(image: Image.Image) -> str:
    """
    Görselden Türkçe ve İngilizce metin çıkarır.
    Düşük güven skoruna sahip kelimeleri filtreler.
    """

    image = image.convert("RGB")

    # Gri tonlama
    gray = ImageOps.grayscale(image)

    # Kontrast artırma
    enhanced = ImageEnhance.Contrast(gray).enhance(1.5)

    # Kelime bazlı OCR ve güven skorları
    data = pytesseract.image_to_data(
        enhanced,
        lang="tur+eng",
        config="--psm 11",
        output_type=Output.DICT
    )

    lines = {}

    for i, raw_text in enumerate(data["text"]):

        text = raw_text.strip()

        if not text:
            continue

        confidence = float(data["conf"][i])

        if confidence < MIN_CONFIDENCE:
            continue

        line_key = (
            data["page_num"][i],
            data["block_num"][i],
            data["par_num"][i],
            data["line_num"][i]
        )

        lines.setdefault(line_key, []).append(text)

    extracted_text = "\n".join(
        " ".join(words)
        for words in lines.values()
    )

    return extracted_text.strip()
