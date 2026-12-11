
import re

from modules.retriever import normalize


EXPANSION_RULES = [
    (
        r"\b(kare\s*kod|qr\s*kod)\w*",
        "QR kod quishing"
    ),
    (
        r"\btek kullanımlık (şifre|kod|parola)\w*",
        "OTP SMS doğrulama kodu"
    ),
    (
        r"\b(kilit simgesi|adres çubuğu|https)\w*",
        "HTTPS tarayıcı bağlantı güvenliği"
    ),
    (
        r"\b(ses taklidi|sesini taklit|ses klonlama)\w*",
        "deepfake yapay zekâ ses taklidi"
    ),
    (
        r"\b(link|bağlantı)\w*",
        "link bağlantı URL"
    ),
    (
        r"\b(tıkladım|tıkladıysam|link açtım|bağlantı açtım)\w*",
        "şüpheli bağlantıya tıkladım"
    ),
    (
        r"\b(şifremi değiştiremiyorum|şifremi değiştiremiyorsam)\w*",
        "hesap kurtarma erişim güvenliği"
    ),
]


def expand_query(question: str) -> str:

    normalized_question = normalize(question)

    additions = []

    for pattern, expansion in EXPANSION_RULES:

        if re.search(
            normalize(pattern),
            normalized_question
        ):
            additions.append(expansion)

    if not additions:
        return question

    additions = list(dict.fromkeys(additions))

    return question + " " + " ".join(additions)
