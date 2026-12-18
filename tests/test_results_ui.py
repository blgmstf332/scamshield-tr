"""ui/results.py için Streamlit AppTest ile ekran testleri.

Gerçek model kullanılmaz; sahte predictor ile core.pipeline çıktısı üretilir.
Çalıştırma: python -m unittest tests.test_results_ui
"""

import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None


ROOT = Path(__file__).resolve().parents[1]

SCRIPT = """
import sys
sys.path.insert(0, {root!r})

import streamlit as st
from core.pipeline import analyze_text
from ui.results import render_analysis_result

def fixed(label, n, s, p):
    def predictor(text):
        return {{
            "label": label,
            "model_version": "test-model",
            "class_probabilities": {{"normal": n, "spam": s, "phishing": p}},
        }}
    return predictor

def missing(text):
    raise FileNotFoundError("model yok")

case = st.session_state.get("case", "p5")
cases = {{
    "p5": ("Bilgisayarınızda virüs tespit edildi. Uzaktan erişim uygulamasını "
           "yükleyin ve bağlantı kodunuzu paylaşın.", fixed("normal", 0.957, 0.02, 0.023)),
    "uncertain": ("Merhaba nasılsın", fixed("normal", 0.45, 0.35, 0.20)),
    "promo": ("Yeni sezonda %30 indirim! Kampanyayı kaçırmayın.", fixed("spam", 0.1, 0.85, 0.05)),
    "link": ("Paketiniz için tıklayın https://bit.ly/3abc <b>x</b>", fixed("phishing", 0.1, 0.1, 0.8)),
    "missing": ("Kodu bana söyleyin lütfen", missing),
    "clean": ("Yarın toplantı 14.00'te.", fixed("normal", 0.95, 0.03, 0.02)),
    "promo_normal": ("peçetelerde yüzde 50 indirim. Lütfen bayimize uğrayarak bu tekliften yararlanın",
                     fixed("normal", 0.73, 0.25, 0.02)),
    "iban": ("Şu ibana 100 tl gönder yoksa ceza alırsın", fixed("normal", 0.999, 0.0, 0.001)),
    "fast": ("Degerli musterimiz, OZ**** DE**** tarafindan gonderilen 7.475,00 TL tutarindaki "
             "FAST para transferi hesabiniza gecmistir. Odeabank Iletisim Merkezi'ni "
             "arayabilirsiniz. BOO2", fixed("spam", 0.006, 0.994, 0.0)),
}}
text, predictor = cases[case]
render_analysis_result(analyze_text(text, predictor))
"""


def run(case):
    at = AppTest.from_string(SCRIPT.format(root=str(ROOT)), default_timeout=30)
    at.session_state["case"] = case
    at.run()
    return at


def banner(at):
    return " ".join(str(getattr(e, "proto", e)) for e in at.get("html"))


def texts(elements):
    return " ".join(str(e.value) for e in elements)


@unittest.skipIf(AppTest is None, "streamlit kurulu değil")
class ResultsUiTests(unittest.TestCase):

    def test_p5_celiski_uyarisi(self):
        at = run("p5")
        self.assertFalse(at.exception)
        self.assertIn("Neden yüksek risk", texts(at.error))
        self.assertIn("Yüksek risk: olası dolandırıcılık", banner(at))
        self.assertIn("Model sınıflandırması: Normal", banner(at))
        self.assertIn("Uzaktan erişim", " ".join(m.value for m in at.markdown))

    def test_belirsiz(self):
        at = run("uncertain")
        self.assertFalse(at.exception)
        self.assertIn("Neden belirsiz", texts(at.warning))
        self.assertIn("Belirsiz", banner(at))

    def test_promosyon_iys(self):
        at = run("promo")
        self.assertFalse(at.exception)
        self.assertIn("İYS", texts(at.info))

    def test_link_ve_html_kacis(self):
        at = run("link")
        self.assertFalse(at.exception)
        self.assertIn("Kısaltılmış bağlantı", texts(at.warning))
        # Kullanıcı metni düz metin olarak gösterilir.
        self.assertTrue(any("bit.ly" in str(t.value) for t in at.text))
        self.assertFalse(any("<b>" in m.value and "\\<b" not in m.value for m in at.markdown))

    def test_model_yok(self):
        at = run("missing")
        self.assertFalse(at.exception)
        self.assertIn("Model dosyaları bulunamadı", texts(at.error))
        self.assertIn("kural tabanlı", texts(at.info))

    def test_iban_genel_sonuc_yuksek_risk(self):
        at = run("iban")
        self.assertFalse(at.exception)
        self.assertIn("Yüksek risk: olası dolandırıcılık", banner(at))
        self.assertNotIn("Normal mesaj", banner(at))

    def test_banka_bildirimi_belirsiz(self):
        at = run("fast")
        self.assertFalse(at.exception)
        self.assertIn("Belirsiz", banner(at))
        self.assertNotIn("Spam / ticari mesaj", banner(at))
        self.assertIn("işlem bildirimi", texts(at.warning))
        self.assertNotIn("İYS", texts(at.info))

    def test_model_normal_ama_kampanya(self):
        at = run("promo_normal")
        self.assertFalse(at.exception)
        self.assertIn("Ticari / kampanya içeriği olabilir", banner(at))
        self.assertIn("Model sınıflandırması: Normal", banner(at))
        self.assertIn("İYS", texts(at.info))

    def test_temiz(self):
        at = run("clean")
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        self.assertEqual(len(at.warning), 0)
        self.assertIn("Normal mesaj", banner(at))


if __name__ == "__main__":
    unittest.main()
