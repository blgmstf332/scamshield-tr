"""modules.message_signals birim testleri.

Örnekler projenin kendi elle yazılmış teşhis örneklerinden (P5, Z1-Z5,
N1-N6, short_sms_candidates) ve handoff'taki sınır vakalarından alınmıştır.
Bunlar kural davranışını sabitlemek içindir; model başarısı ölçmez.
"""

import unittest

from modules.message_signals import detect_signals, extract_urls


def codes(text):
    return {s["code"] for s in detect_signals(text)["signals"]}


def risk(text):
    return detect_signals(text)["risk_level"]


class ScamSignalTests(unittest.TestCase):

    def test_p5_uzaktan_erisim(self):
        text = (
            "Bilgisayarınızda virüs tespit edildi. Sorunu çözmek için uzaktan "
            "erişim uygulamasını yükleyin ve bağlantı kodunuzu paylaşın."
        )
        self.assertIn("REMOTE_ACCESS_APP", codes(text))
        self.assertIn("SHARE_CODE_OR_PASSWORD", codes(text))
        self.assertEqual(risk(text), "high")

    def test_anydesk(self):
        self.assertEqual(risk("Destek için AnyDesk indirip numarayı yazar mısınız"), "high")

    def test_otp_iste(self):
        text = (
            "Müşteri temsilcisiyim. Şüpheli işlemi iptal etmek için telefonunuza "
            "gelen tek kullanımlık kodu bana söyleyin."
        )
        self.assertIn("SHARE_CODE_OR_PASSWORD", codes(text))
        self.assertEqual(risk(text), "high")

    def test_turkce_karaktersiz_whatsapp(self):
        text = "kanka telefonuna yanlislikla kod gelmis onu bana atar misin"
        self.assertIn("SHARE_CODE_OR_PASSWORD", codes(text))

    def test_kod_gerekliligi(self):
        text = "Hesabınız 30 dakika içerisinde kapatılacaktır. Şifrenizi ve doğrulama kodunuzu iletmeniz gerekiyor."
        self.assertIn("SHARE_CODE_OR_PASSWORD", codes(text))
        self.assertIn("URGENCY", codes(text))

    def test_teslimat_ucreti(self):
        text = "Kargonuz teslim edilemedi. Yeniden teslimat için ücret ödemeniz gerekiyor. İşlemi hemen tamamlayın."
        self.assertEqual(risk(text), "high")

    def test_pasif_ucret_zorunlulugu(self):
        text = "Kargonuz teslim edilemediğinden teslimi için ek ücret ödenmesi gerekmektedir"
        self.assertIn("UPFRONT_FEE", codes(text))

    def test_on_odeme_yaparak(self):
        self.assertIn("UPFRONT_FEE", codes("Burs kazandınız! Ön ödeme yaparak ödülünüzü alın."))

    def test_sifre_guncelle_tehdit(self):
        self.assertEqual(risk("Banka hesabınız bloke edildi. Şifrenizi güncelleyin."), "high")

    def test_kart_bilgisi_iletin(self):
        self.assertEqual(risk("Abonelik borcunuz var. Kart bilgilerinizi mesajla iletin."), "high")

    def test_gonderiniz_emir(self):
        self.assertIn("SHARE_CODE_OR_PASSWORD", codes("Kodunuzu bize gönderiniz."))

    def test_gayriresmi_ibana_gonder(self):
        self.assertEqual(risk("Şu ibana 100 tl gönder yoksa ceza alırsın"), "high")

    def test_kayit_ucreti(self):
        text = (
            "İş başvurunuz kabul edildi. İşe giriş işlemlerini başlatmak için "
            "öncelikle 2.500 TL kayıt ve dosya ücreti göndermeniz gerekiyor."
        )
        self.assertIn("UPFRONT_FEE", codes(text))

    def test_iban_para(self):
        text = "Abla acil lazım 3000 TL şu IBAN'a gönderir misin TR12 0006 1000 0000 1234 5678 90"
        self.assertIn("SEND_MONEY_OR_IBAN", codes(text))
        self.assertEqual(risk(text), "high")

    def test_bilgi_dogrula_ve_tehdit(self):
        text = "Banka hesabınız askıya alındı. Hemen kimliğinizi doğrulayın."
        self.assertIn("SHARE_PII", codes(text))
        self.assertEqual(risk(text), "high")

    def test_bahis(self):
        self.assertEqual(risk("500 TL deneme bonusu ve 100 freespin seni bekliyor!"), "high")

    def test_link_ve_tehdit_orta(self):
        text = "PTT: Gönderiniz teslim edilemedi, adresinizi güncelleyin ptt-teslimat.xyz/tr"
        self.assertIn("CONTAINS_LINK", codes(text))
        self.assertIn(risk(text), {"medium", "high"})


class HardNegativeTests(unittest.TestCase):
    """Aynı kelimeleri içeren meşru mesajlar yüksek uyarı üretmemeli."""

    def assertNotHigh(self, text):
        self.assertNotEqual(risk(text), "high", msg=detect_signals(text))

    def test_kodu_paylasmayin(self):
        text = "Güvenlik nedeniyle doğrulama kodunuzu hiç kimseyle paylaşmayın. Banka çalışanları sizden bu kodu istemez."
        self.assertNotIn("SHARE_CODE_OR_PASSWORD", codes(text))
        self.assertEqual(risk(text), "none")

    def test_gonderiniz_isim(self):
        # "Gönderiniz" = kargonuz; emir kipi sayılmamalı.
        self.assertNotIn("UPFRONT_FEE", codes("Gönderiniz gümrükte takıldı"))
        self.assertEqual(risk("Gönderiniz dağıtıma çıkarılmıştır."), "none")

    def test_fast_bildirimi(self):
        text = ("Degerli musterimiz, OZ**** DE**** tarafindan gonderilen 7.475,00 TL "
                "tutarindaki FAST para transferi hesabiniza gecmistir. B002")
        result = detect_signals(text)
        self.assertEqual(result["risk_level"], "none")
        self.assertFalse(result["is_promotional"])
        self.assertTrue(result["is_transaction_notice"])

    def test_gunluk_para_cumlesi(self):
        self.assertEqual(risk("Yarın 100 TL getiririm, akşam görüşürüz"), "none")

    def test_otp_mesaji(self):
        text = "Doğrulama kodunuz: 482913. Bu kodu kimseyle paylaşmayınız."
        self.assertNotIn("SHARE_CODE_OR_PASSWORD", codes(text))

    def test_edevlet_sifre(self):
        self.assertEqual(risk("e-Devlet şifrenizi kimseyle paylaşmayınız."), "none")

    def test_kart_islemi(self):
        self.assertEqual(risk("Kartınızla yapılan 250 TL işlem tamamlandı."), "none")

    def test_yeni_cihaz(self):
        self.assertEqual(risk("Hesabınıza yeni bir cihazdan giriş yapılmıştır."), "none")

    def test_sifre_gonderildi_pasif(self):
        text = "Yeni şifreniz kayıtlı e-posta adresinize gönderilmiştir."
        self.assertNotIn("SHARE_CODE_OR_PASSWORD", codes(text))

    def test_vergi_tarihi(self):
        self.assertNotHigh("Vergi ödeme tarihiniz yaklaşmaktadır.")

    def test_kargo_dagitimda(self):
        self.assertEqual(
            risk("Kargo gönderiniz dağıtıma çıkarılmıştır. Teslimat durumunu resmi uygulamamızdan takip edebilirsiniz."),
            "none",
        )

    def test_toplanti(self):
        self.assertEqual(risk("Merhaba, yarın saat 14.00'teki toplantımızı unutma. Görüşmek üzere."), "none")

    def test_indirim_kodu_promosyon(self):
        text = "Yeni sezonda %30 indirim! Sepette INDIRIM30 indirim kodunu girin."
        result = detect_signals(text)
        self.assertNotIn("SHARE_CODE_OR_PASSWORD", codes(text))
        self.assertTrue(result["is_promotional"])
        self.assertEqual(result["risk_level"], "none")

    def test_pretext_tek_basina_yuksek_degil(self):
        # Handoff 5.4-4: eylem talebi olmayan ilk temas doğrudan SCAM değil.
        text = "Anne hattım arızalandı bu yeni numaram kaydet"
        self.assertIn("NEW_NUMBER_PRETEXT", codes(text))
        self.assertEqual(risk(text), "low")


class PromotionTests(unittest.TestCase):

    def test_s1(self):
        text = "Yeni sezon ürünlerimizde yüzde 30 indirim başladı. Kampanyamızı mağazamızdan inceleyebilirsiniz."
        self.assertTrue(detect_signals(text)["is_promotional"])

    def test_s3(self):
        text = "Fırsatı kaçırmayın! Tüm ayakkabı modellerimizde hafta sonuna özel indirim uygulanmaktadır."
        self.assertTrue(detect_signals(text)["is_promotional"])


class UrlTests(unittest.TestCase):

    def test_extract(self):
        text = "Detay: https://bit.ly/3abc ve www.ornek.com.tr adresi, mail info@banka.com.tr"
        self.assertEqual(extract_urls(text), ["https://bit.ly/3abc", "www.ornek.com.tr"])

    def test_bare_domain(self):
        self.assertEqual(extract_urls("Ödeyin: example.com/odeme."), ["example.com/odeme"])

    def test_shortener_flag(self):
        result = detect_signals("Paketiniz için tıklayın https://bit.ly/3abc")
        self.assertTrue(result["urls"][0]["is_shortener"])
        self.assertIn("SUSPICIOUS_URL_STRUCTURE", codes("Paketiniz için tıklayın https://bit.ly/3abc"))

    def test_ip_url(self):
        result = detect_signals("Giriş için http://192.168.10.5/login")
        self.assertTrue(result["urls"][0]["red_flags"])

    def test_hxxp(self):
        result = detect_signals("hxxp://sahte-banka.xyz/giris")
        self.assertEqual(result["urls"][0]["status"], "success")


class InputTests(unittest.TestCase):

    def test_bos(self):
        self.assertEqual(detect_signals("")["risk_level"], "none")

    def test_tip(self):
        with self.assertRaises(TypeError):
            detect_signals(None)

    def test_kanit_orijinal_metinde(self):
        text = "Hesabınız tehlikede. SMS kodunuzu bize iletin."
        for signal in detect_signals(text)["signals"]:
            self.assertIn(signal["evidence"], text)


if __name__ == "__main__":
    unittest.main()
