"""ScamShield TR - model sonuçlarını arayüzde gösterir."""

import math
from typing import Any

import streamlit as st


LABELS = {
    "normal": ("✅", "Normal mesaj", "normal"),
    "spam": ("📨", "Spam şüphesi", "spam"),
    "phishing": ("🛡️", "Phishing şüphesi", "phishing"),
}


def _valid_scores(values: Any) -> bool:
    """Modelin üç sınıf için 0-1 aralığında skor döndürdüğünü doğrular."""
    if not isinstance(values, dict) or set(values) != set(LABELS):
        return False

    for value in values.values():
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            return False
        if not math.isfinite(value) or not 0 <= value <= 1:
            return False

    return abs(sum(values.values()) - 1.0) <= 0.02


def render_analysis_result(result: dict[str, Any]) -> None:
    """Pipeline sonucunu metin, OCR ve Whisper için aynı biçimde gösterir."""
    if not isinstance(result, dict):
        st.error("Geçersiz analiz yanıtı alındı.")
        return

    status = result.get("status")
    text = result.get("text", "")

    with st.container(border=True):
        st.markdown("### 🧾 Analiz Sonucu")

        if status == "error":
            st.warning(str(result.get("message") or "Metin analiz edilemedi."))
            return

        if status == "model_pending":
            st.html(
                '<div class="ss-result-pending">'
                '<strong>🔧 Metin analize hazır</strong>'
                '<p>BERTurk modeli henüz bağlı değil. '
                'Şu anda gerçek sınıflandırma yapılmadı.</p>'
                '</div>'
            )
            if isinstance(text, str) and text:
                st.caption(f"Hazırlanan metin: {len(text)} karakter")
                with st.expander("Analize gönderilecek metni göster"):
                    st.text(text)
            return

        if status != "success":
            st.error("Analiz yanıtının durumu tanınmıyor.")
            return

        label = str(result.get("label") or "").strip().lower()
        if label not in LABELS:
            st.error("Model tanınmayan bir sınıf etiketi döndürdü.")
            return

        icon, title, css_class = LABELS[label]
        # Bu HTML içine kullanıcıdan/modelden gelen serbest metin eklemiyoruz.
        st.html(
            f'<div class="ss-result-banner ss-result-{css_class}">'
            f'<span class="ss-result-icon">{icon}</span>'
            '<div><span class="ss-result-eyebrow">MODEL SINIFLANDIRMASI</span>'
            f'<h3>{title}</h3></div></div>'
        )

        model_version = result.get("model_version")
        if isinstance(model_version, str) and model_version:
            st.caption(f"Model sürümü: {model_version}")

        st.markdown("#### Modelin sınıf skorları")
        scores = result.get("class_probabilities")
        if _valid_scores(scores):
            for key, display in (
                ("normal", "Normal"),
                ("spam", "Spam"),
                ("phishing", "Phishing"),
            ):
                score = float(scores[key])
                st.progress(score, text=f"{display}: %{score * 100:.1f}")
        else:
            st.caption("Sınıf skorları henüz sağlanmadı veya geçerli formatta değil.")

        st.caption(
            "Bu yüzdeler modelin sınıf skorlarıdır; dolandırıcılığın "
            "gerçek dünyadaki kesin olasılığını göstermez."
        )

        st.markdown("#### Şüpheli noktalar")
        flags = result.get("red_flags")
        if isinstance(flags, list) and any(isinstance(x, str) and x.strip() for x in flags):
            for flag in flags:
                if isinstance(flag, str) and flag.strip():
                    st.write("• " + flag.strip())
            st.caption(
                "Bu bulgular, URL ve içerik kontrollerinden üretilir. "
                "BERTurk modelinin içsel açıklaması olarak yorumlanmamalıdır."
            )
        else:
            st.caption("Ek risk bulgusu sağlanmadı. Bu, mesajın güvenli olduğunu kanıtlamaz.")

        explanation = result.get("explanation")
        if isinstance(explanation, str) and explanation.strip():
            st.markdown("#### Sistem açıklaması")
            st.write(explanation.strip())

        if isinstance(text, str) and text:
            with st.expander("İncelenen metni görüntüle"):
                st.text(text)

        st.info(
            "Bu değerlendirme bir yardımcı araçtır. Şüpheli işlemler için "
            "kurumun resmî kanallarından doğrulama yapın."
        )
