
def analyze_text(text: str) -> dict:
    """
    Metin, OCR ve Whisper çıktılarının ortak analiz noktası.

    BERTurk henüz bağlanmadığı için sınıflandırma yapmaz.
    """

    if not isinstance(text, str):
        raise TypeError("Analiz girdisi metin olmalıdır.")

    cleaned_text = text.strip()

    if not cleaned_text:
        return {
            "status": "error",
            "message": "Analiz edilecek metin boş.",
            "label": None,
            "class_probabilities": None,
            "red_flags": []
        }

    return {
        "status": "model_pending",
        "message": "Metin hazır. BERTurk modeli henüz bağlı değil.",
        "text": cleaned_text,
        "label": None,
        "class_probabilities": None,
        "red_flags": []
    }
