
from functools import lru_cache
from faster_whisper import WhisperModel


@lru_cache(maxsize=1)
def load_whisper_model():
    """
    Daha yüksek doğruluk için small modelini yükler.
    Model yalnızca bir kez yüklenir.
    """
    return WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )


def transcribe_audio(audio_path: str) -> str:
    """
    Türkçe konuşmaları metne dönüştürür.
    """

    model = load_whisper_model()

    segments, info = model.transcribe(
        audio_path,
        language="tr",
        task="transcribe",
        beam_size=5,
        temperature=0.0,
        vad_filter=True,
        initial_prompt=(
            "Bu konuşma Türkçedir. "
            "Tebrikler, kazandınız, hesabınız, şifreniz, "
            "banka, kargo, ödül, doğrulama."
        )
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
    )

    return text.strip()
