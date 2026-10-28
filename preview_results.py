"""SADECE GELİŞTİRME DEMOSU: Bu örnekler gerçek model tahmini DEĞİLDİR."""
from pathlib import Path
import streamlit as st
from ui.results import render_analysis_result

st.set_page_config(page_title="ScamShield TR - Sonuç Ekranı DEMO", page_icon="🛡️")
root = Path(__file__).parent
for path in (root / "assets/style.css", root / "assets/results.css"):
    if path.exists():
        st.html(f"<style>{path.read_text(encoding='utf-8')}</style>")

st.title("🧪 Sonuç Ekranı Önizlemesi")
st.warning("SADECE ARAYÜZ TESTİ: Aşağıdaki veriler hayalîdir, gerçek BERTurk tahmini değildir.")

choice = st.selectbox("Gösterilecek örnek:", ["Model bekliyor", "Normal", "Spam", "Phishing"])

examples = {
    "Model bekliyor": {
        "status": "model_pending", "message": "Model henüz bağlı değil.",
        "label": None, "text": "Bu bir test mesajıdır.",
        "class_probabilities": None, "red_flags": [],
    },
    "Normal": {
        "status": "success", "label": "normal", "model_version": "DEMO",
        "text": "Toplantımız yarın saat 10.00'da.",
        "class_probabilities": {"normal": 0.90, "spam": 0.07, "phishing": 0.03},
        "red_flags": [],
    },
    "Spam": {
        "status": "success", "label": "spam", "model_version": "DEMO",
        "text": "Bugüne özel indirim fırsatı!",
        "class_probabilities": {"normal": 0.05, "spam": 0.89, "phishing": 0.06},
        "red_flags": ["Tekrarlanan promosyon ifadesi"],
    },
    "Phishing": {
        "status": "success", "label": "phishing", "model_version": "DEMO",
        "text": "Hesabınız kapatılacak, bilgilerinizi hemen doğrulayın.",
        "class_probabilities": {"normal": 0.03, "spam": 0.07, "phishing": 0.90},
        "red_flags": ["Acil işlem yapmaya yönlendirme", "Hesabın kapanacağı tehdidi"],
    },
}

render_analysis_result(examples[choice])
