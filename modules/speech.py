
import os
from pathlib import Path
from functools import lru_cache

from faster_whisper import WhisperModel


@lru_cache(maxsize=1)
def load_whisper_model():

    local_model = (
        Path(__file__).resolve().parents[2]
        / "whisper-medium-local"
    )

    model_path = os.getenv("SCAMSHIELD_WHISPER_MODEL_PATH")

    if not model_path:
        model_path = str(local_model) if local_model.is_dir() else "medium"

    return WhisperModel(
        model_path,
        device="cpu",
        compute_type="int8"
    )


def transcribe_audio(audio_path: str) -> str:

    model = load_whisper_model()

    segments, info = model.transcribe(
        audio_path,
        language="tr",
        task="transcribe",
        beam_size=8,
        temperature=0.0,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=(
            "Bu kayıt Türkiye Türkçesiyle yapılmış "
            "doğal bir konuşmadır."
        )
    )

    return " ".join(
        segment.text.strip()
        for segment in segments
        if segment.text.strip()
    ).strip()
