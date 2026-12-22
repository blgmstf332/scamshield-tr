
from io import BytesIO
from pathlib import Path
import hashlib
import os
import tempfile
from modules.ocr_cleaner import clean_ocr_text
import streamlit as st

# ---------------------------------------------------------
# 1. Sayfa ve tema ayarlari
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="ScamShield TR",
    page_icon=str(BASE_DIR / "assets" / "scamshield_logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

st.set_option("client.toolbarMode", "minimal")

# Sonuc ekrani CSS
results_css_path = BASE_DIR / "assets" / "results.css"

if results_css_path.exists():
    st.html(
        f"<style>{results_css_path.read_text(encoding='utf-8')}</style>"
    )

# Ana arayuz temasi
theme_css_path = BASE_DIR / "ui" / "glass_theme.css"

if theme_css_path.exists():
    st.html(
        f"<style>{theme_css_path.read_text(encoding='utf-8')}</style>"
    )

# Analiz modulleri
from PIL import Image
from core.url_pipeline import analyze_url_full
from core.pipeline import analyze_text
from modules.ocr import extract_text_from_image
from modules.speech import transcribe_audio
from ui.results import render_analysis_result
from modules.berturk_v3 import predict_text
from core.rag_pipeline import ask_chatbot
# ---------------------------------------------------------
# 2. Ortak yardımcı fonksiyonlar
# ---------------------------------------------------------


def show_analysis_result(text: str) -> None:

    if not text or not text.strip():
        st.warning("Lütfen analiz edilecek bir metin girin.")
        return

    with st.spinner("Yapay zekâ mesajı analiz ediyor..."):
        result = analyze_text(
            text.strip(),
            predictor=predict_text,
        )

    render_analysis_result(result)


def reset_text_analysis() -> None:
    """Metin ekranını yeni analiz için boş başlangıç hâline döndürür."""
    st.session_state.pop("text_analysis", None)
    st.session_state.pop("text_message_input", None)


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
# Modern UI: only the selected analysis module is rendered.
with st.sidebar:
    st.html("""
    <div class="ss-nav-brand"><img class="ss-logo" alt="ScamShield" src="data:image/png;base64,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"><div>
    <strong>ScamShield<span class="ss-brand-accent"> TR</span></strong>
    <a href="/" target="_self"
   style="text-decoration:none; color:inherit; display:block; cursor:pointer;"
   title="Sayfayı yenile">
    <small>AI SECURITY STUDIO</small></div></div></a>
    """)
    st.caption("ÇALIŞMA ALANI")
    page = st.radio(
        "Analiz modülü",
        ["Metin Analizi", "Görsel Analizi", "Ses Analizi", "URL Kontrolü", "AI Asistan", "Hakkında"],
        label_visibility="collapsed",
        key="ss_active_page",
        format_func=lambda p: {
            "Metin Analizi": "▤  Metin Analizi",
            "Görsel Analizi": "▧  Görsel Analizi",
            "Ses Analizi": "♫  Ses Analizi",
            "URL Kontrolü": "↗  URL Kontrolü",
            "AI Asistan": "✦  AI Asistan",
            "Hakkında": "ⓘ  Hakkında",
        }[p],
    )
    st.divider()
    st.caption("Analiz sonuçları kesin güvenlik garantisi vermez.")

st.html('<div class="ss-kicker">✦ &nbsp; SCAMSHIELD INTELLIGENCE</div>')
st.title(page)

# ScamShield About page
if page == "Hakkında":
    import json as _ss_json
    from pathlib import Path as _SSPath
    from urllib.parse import urlsplit as _ss_urlsplit

    st.write("ScamShield TR, şüpheli mesajları, görselleri, ses kayıtlarını ve bağlantıları incelemenize yardımcı olan Türkçe bir dijital güvenlik asistanıdır.")
    st.markdown("### Geliştirenler")
    _ss_profiles_path = _SSPath(__file__).resolve().parent / "ui" / "developers.json"
    _ss_profiles = _ss_json.loads(_ss_profiles_path.read_text(encoding="utf-8"))
    for _ss_person in _ss_profiles:
        with st.container(border=True):
            st.subheader(_ss_person["name"])
            st.caption(_ss_person["role"])
            st.write(_ss_person["description"])
            for _ss_label, _ss_key, _ss_hosts in [
                ("GitHub", "github", {"github.com", "www.github.com"}),
                ("LinkedIn", "linkedin", {"linkedin.com", "www.linkedin.com"}),
            ]:
                _ss_link = _ss_person.get(_ss_key, "").strip()
                if _ss_link:
                    _ss_url = _ss_urlsplit(_ss_link)
                    if _ss_url.scheme == "https" and _ss_url.hostname in _ss_hosts and not _ss_url.username and not _ss_url.password:
                        st.link_button(_ss_label, _ss_link)
    st.caption("Analiz sonuçları kesin güvenlik garantisi vermez.")


if page == "Metin Analizi":

    with st.container(border=True):
        st.write("SMS, WhatsApp veya e-posta metnini aşağıya yapıştırın.")

        # Sonuç saklanır; böylece "Analizi Başlat" yerine "Yeni Analiz" gösterilir.
        analysis = st.session_state.get("text_analysis")

        if analysis is None:
            mesaj = st.text_area(
                "Mesaj içeriği",
                placeholder=(
                    "Örnek: Hesabınız askıya alındı. "
                    "Bilgilerinizi hemen doğrulayın..."
                ),
                height=190,
                key="text_message_input",
            )

            if st.button(
                "🛡️ Analizi Başlat",
                type="primary",
                use_container_width=True,
                key="text_analyze_button",
            ):
                if not mesaj.strip():
                    st.warning("Lütfen analiz edilecek bir metin girin.")
                else:
                    with st.spinner("Yapay zekâ mesajı analiz ediyor..."):
                        result = analyze_text(
                            mesaj.strip(),
                            predictor=predict_text,
                        )
                    st.session_state["text_analysis"] = {
                        "text": mesaj,
                        "result": result,
                    }
                    st.rerun()
        else:
            # Kilitli kutu: ekrandaki sonuç her zaman bu metne aittir.
            st.text_area(
                "Analiz edilen mesaj",
                value=analysis["text"],
                height=190,
                disabled=True,
            )
            st.button(
                "🔄 Yeni Analiz",
                type="primary",
                use_container_width=True,
                key="text_new_analysis_button",
                on_click=reset_text_analysis,
            )
            render_analysis_result(analysis["result"])

    with st.expander("Dolandırıcılık işaretleri"):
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
if page == "Görsel Analizi":
    st.write("Ekran görüntüsü yükleyin, metni okuyup gerekirse düzeltin.")

    uploaded_image = st.file_uploader(
        "Ekran görüntüsü yükleyin",
        type=["png", "jpg", "jpeg", "webp"],
        key="ocr_image_upload",
    )
    sync_uploaded_file(uploaded_image, "ocr")

    if uploaded_image is not None:
        try:
            with Image.open(BytesIO(uploaded_image.getvalue())) as opened_image:
                image = opened_image.convert("RGB")

            st.image(image, caption="Yüklenen ekran görüntüsü", use_container_width=True)

            if st.button("🔎 Görseldeki Metni Oku", key="ocr_read_button"):
                st.session_state.pop("ocr_corrected_text", None)
                with st.spinner("Görseldeki metin okunuyor..."):
                    extracted_text = clean_ocr_text(extract_text_from_image(image))

                if extracted_text:
                    st.session_state["ocr_corrected_text"] = extracted_text
                    st.success("Görselden metin çıkarıldı.")
                else:
                    st.warning("Görselde okunabilir metin bulunamadı.")

            if "ocr_corrected_text" in st.session_state:
                st.info(
                    "**Metni kontrol edin ve düzenleyin**\n\n"
                    "Görselden çıkarılan metinde eksik veya hatalı ifadeler olabilir. "
                    "Aşağıdaki kutuya tıklayarak metni doğrudan düzeltebilirsiniz. "
                    "Analiz, düzenlediğiniz metin üzerinden yapılacaktır.",
                    icon="📝",
                )
                corrected_text = st.text_area(
                    "Çıkarılan metin — düzenlenebilir",
                    key="ocr_corrected_text",
                    height=180,
                )

                if st.button("🛡️ OCR Metnini Analiz Et", key="ocr_analyze_button"):
                    show_analysis_result(corrected_text)

        except Exception as error:
            st.error(f"Görsel işlenirken hata oluştu: {error}")


# 4.3 Ses analizi
if page == "Ses Analizi":
    st.write(
        "Mikrofonla ses kaydedin veya mevcut bir ses "
        "dosyasını yükleyerek analiz edin."
    )

    if "audio_reset_id" not in st.session_state:
        st.session_state["audio_reset_id"] = 0

    def reset_audio_input():
        st.session_state["audio_reset_id"] += 1
        st.session_state.pop("speech_corrected_text", None)
        st.session_state.pop("speech_file_id", None)

    audio_method = st.segmented_control(
        "Ses giriş yöntemi",
        options=["Mikrofonla kaydet", "Ses dosyası yükle"],
        default="Mikrofonla kaydet",
        required=True,
        key="ss_audio_method_segmented",
        on_change=reset_audio_input,
    )

    st.button(
        "🔄 Yeni Ses Kaydı" if audio_method == "Mikrofonla kaydet" else "🔄 Yeni Ses Dosyası",
        key="audio_reset_button",
        on_click=reset_audio_input,
    )

    recording_id = st.session_state["audio_reset_id"]

    if audio_method == "Mikrofonla kaydet":
        st.caption("Kaydı başlatmak için mikrofon simgesine basın.")
        uploaded_audio = st.audio_input(
            "Ses kaydınızı oluşturun",
            sample_rate=16000,
            key=f"microphone_{recording_id}",
        )
    else:
        uploaded_audio = st.file_uploader(
            "Ses dosyası yükleyin",
            type=["mp3", "wav", "m4a"],
            key=f"audio_upload_{recording_id}",
        )

    sync_uploaded_file(uploaded_audio, "speech")

    if uploaded_audio is not None:
        if audio_method == "Ses dosyası yükle":
            st.audio(uploaded_audio)

        if st.button("🎙️ Sesi Metne Dönüştür", key="speech_transcribe_button"):
            temp_path = None
            st.session_state.pop("speech_corrected_text", None)

            try:
                suffix = (
                    ".wav" if audio_method == "Mikrofonla kaydet"
                    else Path(uploaded_audio.name).suffix.lower()
                )
                if suffix not in {".mp3", ".wav", ".m4a"}:
                    raise ValueError("Desteklenmeyen ses dosyası türü.")

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                    temp_path = temp_file.name
                    temp_file.write(uploaded_audio.getvalue())

                with st.spinner("Ses dosyası metne dönüştürülüyor..."):
                    extracted_text = transcribe_audio(temp_path)

                if extracted_text and extracted_text.strip():
                    st.session_state["speech_corrected_text"] = extracted_text.strip()
                    st.success("Ses başarıyla metne dönüştürüldü.")
                else:
                    st.warning("Ses dosyasında anlaşılır konuşma bulunamadı.")

            except Exception as error:
                st.error(f"Ses işlenirken hata oluştu: {error}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        if "speech_corrected_text" in st.session_state:
            st.info(
                "**Konuşma metnini kontrol edin ve düzenleyin**\n\n"
                "Ses kaydı metne dönüştürülürken bazı kelimeler yanlış algılanmış olabilir. "
                "Aşağıdaki kutuya tıklayarak metni doğrudan düzeltebilirsiniz. "
                "Analiz, düzenlediğiniz metin üzerinden yapılacaktır.",
                icon="📝",
            )
            corrected_text = st.text_area(
                "Çıkarılan metin — düzenlenebilir",
                key="speech_corrected_text",
                height=180,
            )

            if st.button("🛡️ Ses Metnini Analiz Et", key="speech_analyze_button"):
                show_analysis_result(corrected_text)


# 4.4 URL analizi - Halil'in modülü henüz bağlanmadı

# 4.4 URL Guvenlik Analizi

if page == "URL Kontrolü":


    st.write(
        "Şüpheli bağlantıları ziyaret etmeden "
        "güvenlik açısından inceleyin."
    )

    url = st.text_input(
        "Kontrol edilecek bağlantı",
        placeholder="https://example.com",
        key="url_input",
    )
    st.caption(
    "Analiz sırasında bağlantı Google Safe Browsing "
    "servisine gönderilir. Hassas bilgi içeren URL'leri paylaşmayın."
    )

    if st.button(
        "🛡️ Bağlantıyı Analiz Et",
        type="primary",
        use_container_width=True,
        key="analyze_url_button",
    ):

        if not url.strip():

            st.warning("Lütfen bir bağlantı girin.")

        else:

            with st.spinner("Bağlantı analiz ediliyor..."):

                result = analyze_url_full(
            url,
            use_reputation=True,
        )

            if result["status"] != "success":

                st.error(result["message"])

            else:

                level = result["risk_level"]

                risk_labels = {
                    "low": "Düşük risk",
                    "medium": "Orta risk",
                    "high": "Yüksek risk",
                    "unknown": "Belirsiz",
                }

                st.divider()
                st.subheader("Analiz Sonucu")

                if level == "high":
                    st.error("🔴 YÜKSEK RİSK")

                elif level == "medium":
                    st.warning("🟠 ORTA RİSK")

                elif level == "low":
                    st.success("🟢 DÜŞÜK RİSK")

                else:
                    st.info("⚪ RİSK BELİRSİZ")

                st.write(result["verdict"])

                structural = result["structural_analysis"]
                reputation = result["reputation_analysis"]

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Risk seviyesi",
                    risk_labels[level],
                )

                c2.metric(
                    "Risk işareti",
                    structural["flag_count"],
                )

                c3.metric(
                    "Protokol",
                    structural["scheme"].upper(),
                )

                st.markdown("#### 🌐 Bağlantı Bilgileri")

                st.text(
                    f"Alan adı: {result['domain']}"
                )

                st.write(
                    f"URL uzunluğu: {structural['url_length']}"
                )

                if structural["scheme_inferred"]:
                    st.caption(
                        "Protokol belirtilmediği için "
                        "HTTPS varsayıldı."
                    )

                st.markdown("#### ⚠️ Yapısal Risk İşaretleri")

                if result["red_flags"]:

                    for flag in result["red_flags"]:
                        st.warning(flag)

                else:

                    st.info(
                        "Belirgin yapısal risk işareti "
                        "bulunamadı."
                    )

                st.markdown("#### 🔍 Tehdit İstihbaratı")

                if reputation.get("reputation_checked"):

                    if reputation["threat_found"]:

                        st.error(
                            "Google Safe Browsing "
                            "tehdit eşleşmesi buldu."
                        )

                        threat_labels = {
                            "MALWARE": "Zararlı yazılım",
                            "SOCIAL_ENGINEERING": "Sosyal mühendislik / Phishing",
                            "UNWANTED_SOFTWARE": "İstenmeyen yazılım",
                            "POTENTIALLY_HARMFUL_APPLICATION": "Potansiyel zararlı uygulama",
                        }

                        for threat in reputation["threat_types"]:

                            st.write(
                                threat_labels.get(threat, threat)
                            )

                    else:

                        st.success(
                            "Bilinen tehdit eşleşmesi "
                            "bulunamadı."
                        )

                    st.caption("Kaynak: Google Safe Browsing")

                elif reputation["status"] == "error":

                    st.warning(
                        reputation.get(
                            "message",
                            "Tehdit sorgulaması başarısız.",
                        )
                    )

                else:

                    st.info(
                        "Harici tehdit sorgulaması yapılmadı."
                    )

                st.divider()
                st.caption(result["disclaimer"])

# 4.5 RAG Chatbot


if page == "AI Asistan":

    from html import escape

    # 1. Sohbet durumunu baslat
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    if "ss_chat_started" not in st.session_state:
        st.session_state.ss_chat_started = False

    chat_active = (
        bool(st.session_state.chat_messages)
        or st.session_state.ss_chat_started
    )

    # 2. Ana tasarim
    st.html("""
    <style>

    .stApp:has(.st-key-ss_chat_history) .block-container {
        max-width: 950px !important;
        padding-top: 3.5rem !important;
        padding-bottom: 0rem !important;
    }

    .stApp:has(.st-key-ss_chat_history) .ss-tip,
    .stApp:has(.st-key-ss_chat_history) .ss-kicker,
    .stApp:has(.st-key-ss_chat_history) .ss-footer {
        display: none !important;
    }

    .st-key-ss_chat_history {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        scrollbar-width: thin;
    }

    .ss-user-row {
        display: flex;
        justify-content: flex-end;
        margin: 8px 0;
    }

    .ss-user-message {
        background: #34304d;
        color: #f1f5f9;
        padding: 12px 18px;
        border-radius: 22px;
        max-width: 75%;
        font-size: 15px;
        line-height: 1.6;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }

    [class*="st-key-ss_assistant_"] {
        background: transparent !important;
        padding: 8px 0 12px;
        overflow-wrap: anywhere;
    }

    .stApp:has(.st-key-ss_chat_history)
    [data-testid="stBottom"],

    .stApp:has(.st-key-ss_chat_history)
    [data-testid="stBottom"] > div {
        background: transparent !important;
        background-image: none !important;
        box-shadow: none !important;
        border: none !important;
    }

    .stApp:has(.st-key-ss_chat_history)
    [data-testid="stBottomBlockContainer"] {
        max-width: 950px !important;
        background: transparent !important;
        padding-bottom: 20px !important;
    }

    </style>
    """)

    # 3. Aktif sohbet icin kompakt tasarim
    if chat_active:

        st.html("""
        <style>

        .stApp:has(.st-key-ss_chat_history)
        .block-container h1:not(.st-key-ss_chat_history h1) {
            font-size: 1.4rem !important;
            line-height: 1.3 !important;
            padding: 0 !important;
            margin: 0 !important;
        }

        </style>
        """)

    # 4. Yeni sohbet butonu
    if st.button("Yeni Sohbet", key="ss_clear_chat"):

        st.session_state.chat_messages = []
        st.session_state.ss_chat_started = False

        st.rerun()

    st.caption(
        "Sorularınız ve yakın sohbet geçmişiniz Gemini API'ye "
        "gönderilir. Hassas bilgilerinizi paylaşmayın."
    )

    # 5. Mesajlari goster
    def render_message(message, index):

        if message["role"] == "user":

            safe_content = escape(message["content"])

            st.html(
                f'<div class="ss-user-row">'
                f'<div class="ss-user-message">{safe_content}</div>'
                f'</div>'
            )

        else:

            with st.container(
                key=f"ss_assistant_{index}"
            ):
                st.markdown(message["content"])

    # 6. Dinamik sohbet alani
    chat_area = st.container(
        height=395 if chat_active else 355,
        border=False,
        key="ss_chat_history",
        autoscroll=chat_active
    )

    with chat_area:

        welcome = st.empty()

        if not st.session_state.chat_messages:

            welcome.html("""
                <div style="
                    text-align:center;
                    padding:60px 10px;
                ">
                    <h2>Size nasıl yardımcı olabilirim?</h2>

                    <p style="color:#94a3b8;">
                        Dijital güvenlik hakkında merak
                        ettiklerinizi sorun.
                    </p>
                </div>
            """)

        for index, message in enumerate(
            st.session_state.chat_messages
        ):
            render_message(message, index)

    # 7. Sohbet modunu etkinlestir
    def activate_chat():

        submitted_text = st.session_state.get(
            "scamshield_chat_input"
        )

        if submitted_text and submitted_text.strip():
            st.session_state.ss_chat_started = True

    # 8. Mesaj giris alani
    with st.container(key="ss_input_container"):

        question = st.chat_input(
            "ScamShield'e sor...",
            key="scamshield_chat_input",
            on_submit=activate_chat
        )

    # 9. Kullanici mesajini isle
    if question and question.strip():

        st.session_state.ss_chat_started = True

        welcome.empty()

        history = st.session_state.chat_messages.copy()

        user_message = {
            "role": "user",
            "content": question.strip()
        }

        st.session_state.chat_messages.append(
            user_message
        )

        with chat_area:

            render_message(
                user_message,
                len(st.session_state.chat_messages) - 1
            )

            with st.spinner("Düşünüyor..."):

                result = ask_chatbot(
                    question.strip(),
                    history=history
                )

            assistant_message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", [])
            }

            st.session_state.chat_messages.append(
                assistant_message
            )

            render_message(
                assistant_message,
                len(st.session_state.chat_messages) - 1
            )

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