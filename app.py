
from pathlib import Path
import streamlit as st
from PIL import Image
from modules.ocr import extract_text_from_image
# Sayfa ayarları
st.set_page_config(
    page_title="ScamShield TR | Siber Güvenlik",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CSS dosyasını yükle
css_path = Path(__file__).parent / "assets" / "style.css"

if css_path.exists():
    css = css_path.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")

# Üst menü
st.html("""
<div class="ss-header">
    <div class="ss-brand">🛡️ ScamShield TR</div>
    <div class="ss-tag">● Yapay Zekâ Destekli Siber Güvenlik</div>
</div>
""")

# Karşılama alanı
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

# Özellik kartları
col1, col2, col3 = st.columns(3)

with col1:
    st.html("""
    <div class="ss-card">
        <h3>🧠 Yapay Zekâ Analizi</h3>
        <p>Türkçe mesajları BERTurk modeliyle
        Normal, Spam ve Phishing olarak sınıflandırmayı hedefler.</p>
    </div>
    """)

with col2:
    st.html("""
    <div class="ss-card">
        <h3>🖼️ Görsel ve Ses</h3>
        <p>OCR ve Whisper teknolojileriyle görsel ve ses
        içeriklerinden metin çıkarılması planlanmaktadır.</p>
    </div>
    """)

with col3:
    st.html("""
    <div class="ss-card">
        <h3>🔐 Akıllı Güvenlik</h3>
        <p>Şüpheli URL'leri inceleyen ve kaynak destekli
        açıklamalar sunan güvenlik sistemi.</p>
    </div>
    """)

st.write("")
st.subheader("🔎 Güvenlik Analiz Merkezi")

# Analiz sekmeleri
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 Metin Analizi",
    "🖼️ Görsel OCR",
    "🎙️ Ses Analizi",
    "🔗 URL Kontrolü",
    "🤖 AI Chatbot"
])

with tab1:
    left, right = st.columns([2, 1], gap="large")

    with left:
        st.markdown("#### Şüpheli Mesajı Analiz Et")
        st.write(
            "SMS, WhatsApp veya e-posta içeriğini "
            "aşağıdaki alana yapıştırın."
        )

        mesaj = st.text_area(
            "Mesaj içeriği",
            placeholder=(
                "Örnek: Hesabınız askıya alındı. "
                "Bilgilerinizi hemen doğrulayın..."
            ),
            height=190
        )

        if st.button(
            "🛡️ Analizi Başlat",
            type="primary",
            use_container_width=True
        ):
            if not mesaj.strip():
                st.warning("Lütfen bir mesaj girin.")
            else:
                st.info(
                    "Mesaj alındı. BERTurk modeli henüz "
                    "bağlanmadığı için analiz yapılmadı."
                )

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
    
with tab2:
    st.markdown("#### 🖼️ Görsel Analizi")
    st.write(
        "SMS, WhatsApp veya e-posta ekran görüntüsünü "
        "yükleyerek içerisindeki yazıları okuyabilirsiniz."
    )

    uploaded_image = st.file_uploader(
        "Ekran görüntüsü yükleyin",
        type=["png", "jpg", "jpeg"],
        key="image_upload"
    )

    if uploaded_image is not None:
        try:
            image = Image.open(uploaded_image)

            st.image(
                image,
                caption="Yüklenen ekran görüntüsü",
                use_container_width=True
            )

            if st.button("🔎 Görseldeki Metni Oku"):
                with st.spinner("Görseldeki metin okunuyor..."):
                    extracted_text = extract_text_from_image(image)

                if extracted_text:
                    st.success("Görselden metin çıkarıldı.")

                    st.text_area(
                        "OCR ile çıkarılan metin",
                        value=extracted_text,
                        height=180
                    )

                    st.info(
                        "Metin başarıyla çıkarıldı. "
                        "Dolandırıcılık sınıflandırması "
                        "BERTurk modeli eklendiğinde yapılacak."
                    )

                else:
                    st.warning(
                        "Görselde okunabilir metin bulunamadı."
                    )

        except Exception as error:
            st.error(f"Görsel işlenirken hata oluştu: {error}")


with tab3:
    st.markdown("#### 🎙️ Ses Analizi")
    uploaded_audio = st.file_uploader(
        "Ses dosyası yükleyin",
        type=["mp3", "wav", "m4a"],
        key="audio_upload"
    )

    if uploaded_audio:
        st.audio(uploaded_audio)
        st.info("Ses dosyası alındı. Whisper henüz bağlanmadı.")

with tab4:
    st.markdown("#### 🔗 URL Güvenlik Kontrolü")

    url = st.text_input(
        "Kontrol edilecek bağlantı",
        placeholder="https://ornek-site.com"
    )

    if st.button("Bağlantıyı İncele"):
        if not url.strip():
            st.warning("Lütfen bir URL girin.")
        else:
            st.info("URL alındı. Güvenlik modülü henüz bağlanmadı.")

with tab5:
    st.markdown("#### 🤖 ScamShield AI Asistanı")
    st.write(
        "Dolandırıcılık yöntemleri ve dijital güvenlik "
        "hakkında sorular sorabileceğiniz alan."
    )
    question = st.text_input(
        "Sorunuz",
        placeholder="Sahte banka mesajını nasıl tanırım?"
    )

    if st.button("Soruyu Gönder"):
        if not question.strip():
            st.warning("Lütfen bir soru yazın.")
        else:
            st.info("RAG chatbot henüz bağlanmadı.")

# Güvenlik bilgilendirmesi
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
