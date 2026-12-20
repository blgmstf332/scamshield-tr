"""
Selamlaşma, teşekkür ve kısa sohbet mesajları için yerel cevaplar.

Amaç: "selam", "nasılsın", "teşekkürler" gibi mesajlar RAG aramasına
gitmesin; bilgi tabanında karşılığı olmadığı için "kaynak bulamadım"
cevabı yerine kısa ve kibar bir cevap verilsin.

Kurallar:
- Mesajın TAMAMI sohbet ifadesinden oluşmalı. "Merhaba, bu SMS
  dolandırıcılık mı?" gibi içinde soru olan mesajlar None döner ve
  normal RAG akışına gider.
- Cevaplar sabit metindir; LLM çağrısı yapılmaz, mesaj dışarı gönderilmez.
"""

import re

# Uzun mesajlar sohbet sayılmaz; gerçek soru olma ihtimali yüksektir.
MAX_TOKENS = 8

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})

# Tek kelimelik ifadeler, kategoriye göre.
GREETING_WORDS = {
    "selam", "selamlar", "slm", "merhaba", "merhabalar", "mrb", "mrhb",
    "sa", "selamünaleyküm", "selamunaleykum", "selamın", "aleyküm",
    "aleykümselam", "as", "hey", "hi", "hello", "naber",
    "nbr", "günaydın", "iyi", "akşamlar", "geceler", "günler",
    "tünaydın", "hoş", "bulduk", "dostum", "hocam", "kanka", "kolay",
    "gelsin",
}
HOW_ARE_YOU_WORDS = {
    "nasılsın", "nasılsınız", "naber", "nbr", "napıyorsun", "napıyosun",
    "ne", "haber", "yapıyorsun", "nasıl", "gidiyor", "iyimisin",
    "iyi", "misin", "misiniz", "keyifler", "nasıldır",
}
THANKS_WORDS = {
    "teşekkürler", "teşekkür", "ederim", "ederiz", "sağol", "sağ", "ol",
    "olun", "sağolun", "eyvallah", "tşk", "tşkr", "tsk", "tesekkurler",
    "çok", "thanks", "thank", "you", "mersi", "eline", "emeğine",
    "sağlık",
}
BYE_WORDS = {
    "görüşürüz", "hoşça", "kal", "kalın", "bay", "bye", "bb", "iyi",
    "günler", "akşamlar", "geceler", "kolay", "gelsin",
}
WHO_WORDS = {"kimsin", "nesin"}
WHO_PHRASES = {
    "sen kimsin", "kimsin", "sen nesin", "nesin", "ne yapabilirsin",
    "neler yapabilirsin", "ne işe yarıyorsun", "sen ne yapıyorsun",
    "yardım", "yardım eder misin", "bana yardım eder misin",
    "yardımcı olur musun", "bana yardımcı olur musun",
}

# Tek başına cevap üretmeyen dolgu kelimeleri. "tamam", "evet" gibi onaylar
# bilinçli olarak burada: asistan açıklayıcı soru sorduysa "evet" gerçek bir
# takip cevabıdır ve RAG akışına gitmelidir.
FILLER_WORDS = {
    "ve", "da", "de", "ya", "sen", "siz", "bu", "arada", "ben",
    "tamam", "tmm", "ok", "okey", "peki", "anladım", "anladim", "süper",
    "harika", "güzel", "evet",
}

CAPABILITIES = (
    "Bana şüpheli bir SMS, e-posta veya WhatsApp mesajı hakkında soru "
    "sorabilir, bir bağlantıya tıkladıysanız ya da bilgilerinizi "
    "paylaştıysanız ne yapmanız gerektiğini öğrenebilirsiniz. Örneğin: "
    "*\"Kargo SMS'indeki linke tıkladım, ne yapmalıyım?\"*"
)

ANSWERS = {
    "greeting": "Merhaba! Ben ScamShield TR güvenlik asistanıyım. "
                + CAPABILITIES,
    "how_are_you": "Teşekkürler, iyiyim ve yardıma hazırım. "
                   + CAPABILITIES,
    "thanks": "Rica ederim! Başka bir şüpheli mesaj ya da güvenlik "
              "sorusu olursa yazabilirsiniz.",
    "bye": "Görüşmek üzere! Şüpheli bir mesaj gelirse bağlantıya "
           "tıklamadan önce bana sorabilirsiniz.",
    "who": "Ben ScamShield TR'nin dijital güvenlik asistanıyım. "
           + CAPABILITIES,
}


def _normalize(text: str) -> str:
    text = text.translate(_TR_LOWER).lower()
    # Harf, rakam ve boşluk dışındaki her şeyi (noktalama, emoji) sil.
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _collapse_repeats(token: str) -> str:
    # "selaaam" -> "selam", "merhabaaa" -> "merhaba"
    return re.sub(r"(.)\1{2,}", r"\1", re.sub(r"(.)\1+$", r"\1", token))


def detect_small_talk(question: str) -> str | None:
    """Mesaj yalnızca sohbet ifadesiyse kategori adını döndürür."""

    if not isinstance(question, str):
        return None

    text = _normalize(question)

    if not text:
        return None

    if text in WHO_PHRASES:
        return "who"

    tokens = [_collapse_repeats(t) for t in text.split()]

    if len(tokens) > MAX_TOKENS:
        return None

    groups = {
        "how_are_you": HOW_ARE_YOU_WORDS,
        "thanks": THANKS_WORDS,
        "bye": BYE_WORDS,
        "greeting": GREETING_WORDS,
        "who": WHO_WORDS,
    }
    vocab = set().union(*groups.values(), FILLER_WORDS)

    # Tek bir bilinmeyen kelime bile varsa bu gerçek bir sorudur.
    if any(t not in vocab for t in tokens):
        return None

    content = [t for t in tokens if t not in FILLER_WORDS]

    if not content:
        return None

    # Belirgin ifadeler önce: "selam nasılsın" -> how_are_you,
    # "selam sen kimsin" -> who.
    if any(t in WHO_WORDS for t in content):
        return "who"

    if any(t in {"nasılsın", "nasılsınız", "naber", "nbr", "napıyorsun",
                 "napıyosun", "iyimisin", "gidiyor", "haber",
                 "misin", "misiniz"}
           for t in content):
        return "how_are_you"

    if any(t in THANKS_WORDS - {"çok", "ol", "you"} for t in content):
        return "thanks"

    if any(t in {"görüşürüz", "hoşça", "bay", "bye", "bb", "kal", "kalın"}
           for t in content):
        return "bye"

    if any(t in GREETING_WORDS for t in content):
        return "greeting"

    return None


def small_talk_answer(question: str) -> str | None:
    """Sohbet mesajıysa sabit cevabı, değilse None döndürür."""

    category = detect_small_talk(question)

    if category is None:
        return None

    return ANSWERS[category]
