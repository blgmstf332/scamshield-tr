"""Metin Analizi ekranındaki "Analizi Başlat" / "Yeni Analiz" akışı testleri.

Gerçek model, OCR, ses ve Gemini kullanılmaz; ağır modüller sahteleriyle değiştirilir.
Çalıştırma: python -m unittest tests.test_text_analysis_flow
"""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None


ROOT = Path(__file__).resolve().parents[1]
MESSAGE = "Telefonunuza gelen doğrulama kodunu bana söyleyin"


def fake_predict(text):
    return {
        "label": "phishing",
        "model_version": "test-model",
        "class_probabilities": {"normal": 0.1, "spam": 0.1, "phishing": 0.8},
    }


def fake_modules():
    functions = {
        "modules.berturk_v3": {"predict_text": fake_predict},
        "modules.ocr": {"extract_text_from_image": lambda image: ""},
        "modules.speech": {"transcribe_audio": lambda path: ""},
        "core.rag_pipeline": {"ask_chatbot": lambda *args, **kwargs: {}},
        "core.url_pipeline": {"analyze_url_full": lambda *args, **kwargs: {}},
    }
    modules = {}
    for name, attributes in functions.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        modules[name] = module
    return modules


def labels(at):
    return [button.label for button in at.button]


@unittest.skipIf(AppTest is None, "streamlit kurulu değil")
class TextAnalysisFlowTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(sys.modules, fake_modules())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(self.at.exception)

    def analyze(self, text=MESSAGE):
        self.at.text_area[0].input(text)
        self.at.button(key="text_analyze_button").click().run()
        self.assertFalse(self.at.exception)

    def assert_blank(self):
        self.assertEqual(labels(self.at), ["🛡️ Analizi Başlat"])
        self.assertEqual(self.at.text_area[0].value, "")
        self.assertFalse(self.at.text_area[0].disabled)
        self.assertNotIn("text_analysis", self.at.session_state)

    def test_baslangic_bos(self):
        self.assert_blank()

    def test_analizden_sonra_buton_degisir(self):
        self.analyze()
        self.assertEqual(labels(self.at), ["🔄 Yeni Analiz"])
        self.assertEqual(self.at.text_area[0].value, MESSAGE)
        self.assertTrue(self.at.text_area[0].disabled)
        self.assertTrue(self.at.expander)

    def test_yeni_analiz_her_seyi_siler_ve_tekrar_calisir(self):
        self.analyze()
        self.at.button(key="text_new_analysis_button").click().run()
        self.assertFalse(self.at.exception)
        self.assert_blank()

        self.analyze("İkinci mesaj")
        self.assertEqual(self.at.text_area[0].value, "İkinci mesaj")
        self.assertEqual(labels(self.at), ["🔄 Yeni Analiz"])

    def test_bos_metin_uyari_verir(self):
        self.analyze("   ")
        self.assertEqual(labels(self.at), ["🛡️ Analizi Başlat"])
        self.assertIn("metin girin", self.at.warning[0].value)


if __name__ == "__main__":
    unittest.main()
