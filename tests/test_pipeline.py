
import unittest

from core.pipeline import analyze_text


class PipelineTests(unittest.TestCase):

    def test_model_baglanmadi(self):
        result = analyze_text("  Merhaba  ")

        self.assertEqual(result["status"], "model_pending")
        self.assertEqual(result["text"], "Merhaba")

    def test_bos_metin(self):
        result = analyze_text("   ")

        self.assertEqual(result["status"], "error")

    def test_model_basarili(self):
        # Gerçek BERTurk değil, test amaçlı sahte fonksiyon.
        def fake_predictor(text):
            return {
                "label": "phishing",
                "model_version": "test-model",
                "class_probabilities": {
                    "normal": 0.05,
                    "spam": 0.15,
                    "phishing": 0.80,
                },
            }

        result = analyze_text(
            "Hesabınız bloke edildi",
            fake_predictor
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["label"], "phishing")
        self.assertEqual(result["red_flags"], [])

    def test_gecersiz_etiket(self):
        def bad_predictor(text):
            return {
                "label": "unknown",
                "model_version": "test",
                "class_probabilities": {},
            }

        result = analyze_text("Merhaba", bad_predictor)
        self.assertEqual(result["status"], "error")

    def test_gecersiz_skor(self):
        def bad_predictor(text):
            return {
                "label": "normal",
                "model_version": "test",
                "class_probabilities": {
                    "normal": 0.7,
                    "spam": 0.3,
                    "phishing": 0.4,
                },
            }

        result = analyze_text("Merhaba", bad_predictor)
        self.assertEqual(result["status"], "error")

    def test_etiket_skor_uyumsuzlugu(self):
        def bad_predictor(text):
            return {
                "label": "normal",
                "model_version": "test",
                "class_probabilities": {
                    "normal": 0.1,
                    "spam": 0.2,
                    "phishing": 0.7,
                },
            }

        result = analyze_text("Merhaba", bad_predictor)
        self.assertEqual(result["status"], "error")

    def test_metin_disinda_girdi(self):
        with self.assertRaises(TypeError):
            analyze_text(None)


if __name__ == "__main__":
    unittest.main()
