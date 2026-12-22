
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
        # "bloke edildi" artık bir tehdit sinyali olarak raporlanır.
        self.assertIn("Tehdit veya korku dili", result["red_flags"])
        self.assertFalse(result["is_uncertain"])
        self.assertFalse(result["model_signal_conflict"])
        self.assertFalse(result["probabilities_calibrated"])

    def test_kalibre_bayragi_aktarilir(self):
        def fake_predictor(text):
            return {
                "label": "normal",
                "model_version": "test-model_CAL",
                "class_probabilities": {"normal": 0.7, "spam": 0.2, "phishing": 0.1},
                "calibrated": True,
            }

        result = analyze_text("Toplantı yarın saat 10'da", fake_predictor)
        self.assertTrue(result["probabilities_calibrated"])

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


def _fixed(label, normal, spam, phishing):
    def predictor(text):
        return {
            "label": label,
            "model_version": "test-model",
            "class_probabilities": {
                "normal": normal, "spam": spam, "phishing": phishing,
            },
        }
    return predictor


class SignalIntegrationTests(unittest.TestCase):

    P5 = (
        "Bilgisayarınızda virüs tespit edildi. Sorunu çözmek için uzaktan "
        "erişim uygulamasını yükleyin ve bağlantı kodunuzu paylaşın."
    )

    def test_model_normal_sinyal_yuksek_celiski(self):
        # Gerçek V3 sonucu: P5 için %95,70 normal.
        result = analyze_text(self.P5, _fixed("normal", 0.957, 0.02, 0.023))
        self.assertEqual(result["label"], "normal")  # etiket değişmez
        self.assertTrue(result["model_signal_conflict"])
        self.assertEqual(result["signals"]["risk_level"], "high")

    def test_belirsiz_yakin_skor(self):
        result = analyze_text("Merhaba", _fixed("normal", 0.45, 0.35, 0.20))
        self.assertTrue(result["is_uncertain"])
        self.assertIsNotNone(result["uncertainty_reason"])

    def test_belirsiz_marj(self):
        result = analyze_text("Merhaba", _fixed("spam", 0.38, 0.56, 0.06))
        self.assertTrue(result["is_uncertain"])

    def test_temiz_normal(self):
        result = analyze_text(
            "Yarın saat 14.00'teki toplantımızı unutma.",
            _fixed("normal", 0.93, 0.05, 0.02),
        )
        self.assertFalse(result["is_uncertain"])
        self.assertFalse(result["model_signal_conflict"])
        self.assertEqual(result["red_flags"], [])

    def test_model_dosyasi_yok(self):
        def missing(text):
            raise FileNotFoundError("models/berturk_v3_optimized")

        result = analyze_text(self.P5, missing)
        self.assertEqual(result["status"], "error")
        self.assertIn("Model dosyaları bulunamadı", result["message"])
        # Model yokken de sinyaller kullanıcıya gösterilebilir.
        self.assertEqual(result["signals"]["risk_level"], "high")

    def test_model_bekleniyor_sinyal_var(self):
        result = analyze_text(self.P5)
        self.assertEqual(result["status"], "model_pending")
        self.assertTrue(result["red_flags"])

    def test_link_url_sonucu(self):
        result = analyze_text(
            "Paketiniz için tıklayın https://bit.ly/3abc",
            _fixed("normal", 0.8, 0.1, 0.1),
        )
        self.assertTrue(result["signals"]["urls"][0]["is_shortener"])


    def test_eski_app_parametreleri(self):
        # Yerel app.py channel / enable_email_expert gönderebilir.
        result = analyze_text(
            "Merhaba",
            _fixed("normal", 0.9, 0.05, 0.05),
            channel="email",
            enable_email_expert=True,
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["channel"], "email")
        self.assertFalse(result["email_expert_used"])
        self.assertEqual(result["label"], "normal")


    def test_spam_ama_reklam_yok(self):
        text = (
            "Degerli musterimiz, OZ**** DE**** tarafindan gonderilen 7.475,00 TL "
            "tutarindaki FAST para transferi hesabiniza gecmistir. Her turlu soru "
            "ve destek ihtiyaciniz icin 444 8 444 Odeabank Iletisim Merkezi'ni "
            "arayabilirsiniz. B002"
        )
        result = analyze_text(text, _fixed("spam", 0.006, 0.994, 0.0))
        self.assertEqual(result["label"], "spam")
        self.assertTrue(result["is_uncertain"])
        self.assertIn("işlem bildirimi", result["uncertainty_reason"])
        self.assertFalse(result["signals"]["is_promotional"])
        self.assertEqual(result["final_verdict"], "uncertain")

    def test_ibana_gonder_celiski(self):
        result = analyze_text(
            "Şu ibana 100 tl gönder yoksa ceza alırsın",
            _fixed("normal", 0.999, 0.0, 0.001),
        )
        self.assertTrue(result["model_signal_conflict"])
        self.assertEqual(result["final_verdict"], "high_risk")
        self.assertEqual(result["label"], "normal")

    def test_final_verdict_sirasi(self):
        cases = [
            ("Merhaba", _fixed("normal", 0.95, 0.03, 0.02), "normal"),
            ("peçetelerde yüzde 50 indirim. Lütfen bayimize uğrayarak bu tekliften yararlanın",
             _fixed("normal", 0.73, 0.25, 0.02), "promotion_likely"),
            ("Yeni sezonda %30 indirim!", _fixed("spam", 0.05, 0.9, 0.05), "spam"),
            ("Merhaba", _fixed("phishing", 0.05, 0.05, 0.9), "phishing"),
            ("Merhaba", _fixed("normal", 0.45, 0.35, 0.20), "uncertain"),
            ("Kargonuz teslim edilemedi, hemen bakın www.ornek.com", _fixed("normal", 0.9, 0.05, 0.05), "caution"),
        ]
        for text, predictor, expected in cases:
            with self.subTest(text=text, expected=expected):
                self.assertEqual(analyze_text(text, predictor)["final_verdict"], expected)


if __name__ == "__main__":
    unittest.main()
