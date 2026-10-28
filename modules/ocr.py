
from pathlib import Path
import pytesseract
from PIL import Image, ImageOps, ImageEnhance


# Windows Tesseract kurulum yolu
TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)


def extract_text_from_image(image: Image.Image) -> str:
    """
    Görselden Türkçe ve İngilizce metin çıkarır.

    Parametre:
        image: Pillow Image nesnesi

    Döndürür:
        str: OCR ile çıkarılan metin
    """

    # Görseli RGB formatına çevir
    image = image.convert("RGB")

    # Gri tonlama
    gray = ImageOps.grayscale(image)

    # Kontrastı artır
    enhanced = ImageEnhance.Contrast(gray).enhance(1.5)

    # OCR işlemi
    text = pytesseract.image_to_string(
        enhanced,
        lang="tur+eng",
        config="--psm 6"
    )

    return text.strip()
