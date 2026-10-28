
from io import BytesIO
from pathlib import Path
import hashlib
import os
import tempfile

import streamlit as st
from PIL import Image

from core.pipeline import analyze_text
from modules.ocr import extract_text_from_image
from modules.speech import transcribe_audio


# ---------------------------------------------------------
# 1. Sayfa ve tema ayarları
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScamShield TR | Siber Güvenlik",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    css = css_path.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


# ---------------------------------------------------------
# 2. Ortak yardımcı fonksiyonlar
# ---------------------------------------------------------
def show_analysis_result(text: str) -> None:
    """Metni ortak analiz modülüne gönderir."""
    result = analyze_text(text)

    if result["status"] == "error":
        st.warning(result["message"])
        return

    if result["status"] == "model_pending":
        st.success("Metin ortak analiz sistemine aktarıldı.")
        st.info(result["message"])
    else:
        # BERTurk entegre edildiğinde bu bölüm geliştirilecek.
        st.success("Analiz tamamlandı.")
        st.write(result)

    st.caption(f"Analize hazırlanan karakter sayısı: {len(result['text'])}")


def sync_uploaded_file(uploaded_file, prefix: str) -> None:
    """Yeni dosya seçildiğinde önceki dosyanın metnini temizler."""
    file_id = (
        hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        if uploaded_file is not None
        else None
    )
    state_key = f"{prefix}_file_id"

    if st.session_state.get(state_key) != file_id:
        st.session_state[state_key] = file_id
        st.session_state.pop(f"{prefix}_corrected_text", None)


# ---------------------------------------------------------
# 3. Üst bölüm
# ---------------------------------------------------------
st.html("""
<div class="ss-header">
    <div class="ss-brand">🛡️ ScamShield TR</div>
    <div class="ss-tag">● Yapay Zekâ Destekli Siber Güvenlik</div>
</div>
""")

st.html("""
<section class="ss-hero">
    <span class="ss-pill">✦ Akıllı Dolandırıcılık Analizi</span>
    <h1>Dijital Dünyada<br>Güvenliğinizi Güçlendirin.</h1>
    <p>
        Şüpheli mesajları, e-postaları, ekran görüntülerini,
        ses kayıtlarını ve bağlantıları tek platformda inceleyin.
        Yapay zekâ destekli güvenlik asistanınız ScamShield TR.
    </p>
</section>
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.html("""
    <div class="ss-card">
        <h3>🧠 Yapay Zekâ Analizi</h3>
        <p>Türkçe mesajların Normal, Spam ve Phishing
        olarak sınıflandırılmasını hedefliyoruz.</p>
    </div>
    """)

with col2:
    st.html("""
    <div class="ss-card">
        <h3>🖼️ Görsel ve Ses</h3>
        <p>OCR ve Whisper ile görsellerdeki yazıları
        ve Türkçe konuşmaları metne dönüştürüyoruz.</p>
    </div>
    """)

with col3:
    st.html("""
    <div class="ss-card">
        <h3>🔐 Akıllı Güvenlik</h3>
        <p>URL inceleme ve kaynak destekli açıklamalar
        sunacak güvenlik modülleri geliştiriliyor.</p>
    </div>
    """)

st.write("")
st.subheader("🔎 Güvenlik Analiz Merkezi")


# ---------------------------------------------------------
# 4. Analiz sekmeleri
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 Metin Analizi",
    "🖼️ Görsel OCR",
    "🎙️ Ses Analizi",
    "🔗 URL Kontrolü",
    "🤖 AI Chatbot",
])

# 4.1 Metin analizi
with tab1:
    left, right = st.columns([2, 1], gap="large")

    with left:
        st.markdown("#### Şüpheli Mesajı Analiz Et")
        st.write("SMS, WhatsApp veya e-posta metnini aşağıya yapıştırın.")

        mesaj = st.text_area(
            "Mesaj içeriği",
            placeholder=(
                "Örnek: Hesabınız askıya alındı. "
                "Bilgilerinizi hemen doğrulayın..."
            ),
            height=190,
        )

        if st.button(
            "🛡️ Analizi Başlat",
            type="primary",
            use_container_width=True,
        ):
            show_analysis_result(mesaj)

    with right:
        st.html("""
        <div class="ss-card">
            <h3>⚠️ Dolandırıcılık İşaretleri</h3>
            <p>⏱️ Hemen işlem yapmanızın istenmesi</p>
            <p>🔗 Bilinmeyen bağlantılar</p>
            <p>🔑 Şifre veya doğrulama kodu talepleri</p>
            <p>🎁 Gerçekçi olmayan ödül vaatleri</p>
            <p>🏦 Banka veya kurum taklidi</p>
        </div>
        """)

# 4.2 Görsel OCR
with tab2:
    st.markdown("#### 🖼️ Görsel Analizi")
    st.write("Ekran görüntüsü yükleyin, metni okuyup gerekirse düzeltin.")

    uploaded_image = st.file_uploader(
        "Ekran görüntüsü yükleyin",
        type=["png", "jpg", "jpeg"],
        key="image_upload",
    )
    sync_uploaded_file(uploaded_image, "ocr")

    if uploaded_image is not None:
        try:
            with Image.open(BytesIO(uploaded_image.getvalue())) as opened_image:
                image = opened_image.convert("RGB")

            st.image(image, caption="Yüklenen ekran görüntüsü", use_container_width=True)

            if st.button("🔎 Görseldeki Metni Oku"):
                with st.spinner("Görseldeki metin okunuyor..."):
                    extracted_text = extract_text_from_image(image)

                if extracted_text:
                    st.session_state["ocr_corrected_text"] = extracted_text
                    st.success("Görselden metin çıkarıldı.")
                else:
                    st.session_state.pop("ocr_corrected_text", None)
                    st.warning("Görselde okunabilir metin bulunamadı.")

            if "ocr_corrected_text" in st.session_state:
                corrected_text = st.text_area(
                    "Çıkarılan metin (gerekirse düzeltin)",
                    key="ocr_corrected_text",
                    height=180,
                )

                if st.button("🛡️ OCR Metnini Analiz Et"):
                    show_analysis_result(corrected_text)

        except Exception as error:
            st.error(f"Görsel işlenirken hata oluştu: {error}")

# 4.3 Ses analizi
with tab3:
    st.markdown("#### 🎙️ Ses Analizi")
    st.write("Türkçe ses kaydı yükleyin, konuşmayı metne dönüştürün ve düzeltin.")

    uploaded_audio = st.file_uploader(
        "Ses dosyası yükleyin",
        type=["mp3", "wav", "m4a"],
        key="audio_upload",
    )
    sync_uploaded_file(uploaded_audio, "speech")

    if uploaded_audio is not None:
        st.audio(uploaded_audio)

        if st.button("🎙️ Sesi Metne Dönüştür"):
            temp_path = None

            try:
                suffix = Path(uploaded_audio.name).suffix.lower()
                if suffix not in {".mp3", ".wav", ".m4a"}:
                    raise ValueError("Desteklenmeyen ses dosyası türü.")

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix,
                ) as temp_file:
                    temp_file.write(uploaded_audio.getvalue())
                    temp_path = temp_file.name

                with st.spinner("Ses dosyası metne dönüştürülüyor..."):
                    extracted_text = transcribe_audio(temp_path)

                if extracted_text:
                    st.session_state["speech_corrected_text"] = extracted_text
                    st.success("Ses başarıyla metne dönüştürüldü.")
                else:
                    st.session_state.pop("speech_corrected_text", None)
                    st.warning("Ses dosyasında anlaşılır konuşma bulunamadı.")

            except Exception as error:
                st.error(f"Ses işlenirken hata oluştu: {error}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        if "speech_corrected_text" in st.session_state:
            corrected_text = st.text_area(
                "Çıkarılan metin (gerekirse düzeltin)",
                key="speech_corrected_text",
                height=180,
            )

            if st.button("🛡️ Ses Metnini Analiz Et"):
                show_analysis_result(corrected_text)

# 4.4 URL analizi - Halil'in modülü henüz bağlanmadı
with tab4:
    st.markdown("#### 🔗 URL Güvenlik Kontrolü")
    url = st.text_input(
        "Kontrol edilecek bağlantı",
        placeholder="https://ornek-site.com",
    )

    if st.button("Bağlantıyı İncele"):
        if not url.strip():
            st.warning("Lütfen bir URL girin.")
        else:
            st.info("URL alındı. Güvenlik modülü henüz bağlanmadı.")

# 4.5 RAG chatbot - Halil'in modülü henüz bağlanmadı
with tab5:
    st.markdown("#### 🤖 ScamShield AI Asistanı")
    st.write("Dolandırıcılık yöntemleri ve dijital güvenlik hakkında soru sorun.")

    question = st.text_input(
        "Sorunuz",
        placeholder="Sahte banka mesajını nasıl tanırım?",
    )

    if st.button("Soruyu Gönder"):
        if not question.strip():
            st.warning("Lütfen bir soru yazın.")
        else:
            st.info("RAG chatbot henüz bağlanmadı.")


# ---------------------------------------------------------
# 5. Güvenlik notu ve alt bilgi
# ---------------------------------------------------------
st.write("")
st.html("""
<div class="ss-tip">
    <strong>🛡️ Güvenlik Hatırlatması:</strong>
    Bankalar ve resmî kurumlar adına gelen şüpheli mesajlardaki
    bağlantılara tıklamayın. İşlem yapmadan önce kurumun
    resmî iletişim kanallarından doğrulama yapın.
</div>
""")

st.html("""
<div class="ss-footer">
    ScamShield TR · Yapay Zekâ Destekli Siber Güvenlik Projesi<br>
    Bu sistem yardımcı analiz aracıdır, kesin güvenlik garantisi vermez.
</div>
""")
