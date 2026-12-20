import sys
import types
import unittest
from unittest import mock

from modules.small_talk import detect_small_talk, small_talk_answer


class DetectSmallTalkTests(unittest.TestCase):

    def assertCategory(self, text, expected):
        self.assertEqual(detect_small_talk(text), expected, text)

    def test_selamlasma(self):
        for text in ["selam", "Merhaba!", "Selaaam", "slm", "sa",
                     "günaydın", "iyi akşamlar", "MERHABA 👋",
                     "kolay gelsin"]:
            self.assertCategory(text, "greeting")

    def test_nasilsin(self):
        for text in ["nasılsın", "selam nasılsın?", "Merhaba, nasılsınız",
                     "naber", "slm nbr", "NASILSIN", "iyi misin",
                     "ne haber"]:
            self.assertCategory(text, "how_are_you")

    def test_tesekkur(self):
        for text in ["teşekkürler", "çok teşekkür ederim", "sağol",
                     "sağ ol", "tamam teşekkürler", "eyvallah", "tşk"]:
            self.assertCategory(text, "thanks")

    def test_vedalasma(self):
        for text in ["görüşürüz", "hoşça kal", "bye"]:
            self.assertCategory(text, "bye")

    def test_kimsin(self):
        for text in ["sen kimsin?", "kimsin", "ne yapabilirsin",
                     "selam sen kimsin"]:
            self.assertCategory(text, "who")

    def test_gercek_sorular_rag_akisina_gider(self):
        for text in [
            "Merhaba, kargo SMS'indeki linke tıkladım ne yapmalıyım?",
            "selam bu mesaj dolandırıcılık mı",
            "teşekkürler ama şifremi de paylaştım",
            "nasıl anlarım sahte site olduğunu",
            "iyi bir şifre nasıl olmalı",
            "evet",
            "tamam",
            "peki",
            "ne",
            "",
            "   ",
            "!!!",
        ]:
            self.assertIsNone(detect_small_talk(text), text)

    def test_uzun_mesaj_sohbet_sayilmaz(self):
        self.assertIsNone(detect_small_talk("selam " * 9))

    def test_metin_olmayan_girdi(self):
        self.assertIsNone(detect_small_talk(None))
        self.assertIsNone(small_talk_answer(None))

    def test_cevap_metni(self):
        answer = small_talk_answer("selam nasılsın")
        self.assertIn("iyiyim", answer)
        self.assertIn("şüpheli", answer)
        self.assertIsNone(small_talk_answer("linke tıkladım"))


def _import_rag_pipeline():
    """core.rag_pipeline'ı ağır bağımlılıklar olmadan içe aktarır."""

    stubs = {}

    try:
        import google.genai  # noqa: F401
    except ImportError:
        genai = types.ModuleType("google.genai")
        genai.Client = object
        genai_types = types.ModuleType("google.genai.types")
        errors = types.ModuleType("google.genai.errors")
        errors.APIError = type("APIError", (Exception,), {})
        genai.types = genai_types
        stubs.update({
            "google.genai": genai,
            "google.genai.types": genai_types,
            "google.genai.errors": errors,
        })
        if "google" not in sys.modules:
            google = types.ModuleType("google")
            google.genai = genai
            stubs["google"] = google

    try:
        import httpx2  # noqa: F401
    except ImportError:
        httpx2 = types.ModuleType("httpx2")
        httpx2.TimeoutException = type("TimeoutException", (Exception,), {})
        httpx2.NetworkError = type("NetworkError", (Exception,), {})
        stubs["httpx2"] = httpx2

    # Arama katmanı (sentence-transformers, sklearn) testte yüklenmez.
    expansion = types.ModuleType("modules.query_expansion")
    expansion.expand_query = lambda query: query
    stubs["modules.query_expansion"] = expansion

    retriever = types.ModuleType("modules.retriever_v3")
    retriever.retrieve_documents = mock.Mock(return_value=[])
    stubs["modules.retriever_v3"] = retriever

    # patch.dict(sys.modules) kullanılmıyor: içe aktarma sırasında yüklenen
    # numpy gibi C eklentileri geri alınınca tekrar yüklenemez.
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        sys.modules.pop("core.rag_pipeline", None)
        import core.rag_pipeline as rag
        sys.modules.pop("core.rag_pipeline", None)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    return rag, retriever.retrieve_documents


class AskChatbotSmallTalkTests(unittest.TestCase):

    def setUp(self):
        self.rag, self.retrieve = _import_rag_pipeline()

    def test_selam_rag_ve_gemini_cagirmaz(self):
        with mock.patch.object(self.rag, "get_client") as get_client:
            result = self.rag.ask_chatbot("Selam, nasılsın?")

        self.assertEqual(result["status"], "small_talk")
        self.assertIn("iyiyim", result["answer"])
        self.assertEqual(result["sources"], [])
        self.retrieve.assert_not_called()
        get_client.assert_not_called()

    def test_gercek_soru_eski_akistan_gecer(self):
        result = self.rag.ask_chatbot("Kargo linkine tıkladım ne yapmalıyım")

        self.retrieve.assert_called_once()
        self.assertEqual(result["status"], "no_context")


if __name__ == "__main__":
    unittest.main()
