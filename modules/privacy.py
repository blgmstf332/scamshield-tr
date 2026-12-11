
import re


# Hassas veri tespit kurallari

PATTERNS = [

    # E-posta
    (
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL]"
    ),

    # Turkiye IBAN
    (
        r"\bTR(?:[ -]?\d){24}(?!\d)",
        "[IBAN]"
    ),

    # Telefon numarasi
    (
        r"(?<!\d)(?:(?:\+90|0090|90|0)[ -]?)?"
        r"5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)",
        "[PHONE]"
    ),

    # Kredi / banka karti numarasi
    (
        r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)",
        "[CARD]"
    ),

    # T.C. kimlik numarasi adayi
    (
        r"(?<!\d)[1-9]\d{10}(?!\d)",
        "[TCKN]"
    ),
]


# Dogrulama kodlari
OTP_PATTERN = (
    r"(\b(?:otp|sms kodu|doğrulama kodu|"
    r"onay kodu|tek kullanımlık şifre)"
    r"(?:m|muz|nuz)?\s*[:=]?\s*)"
    r"(\d{4,8})(?!\d)"
)


# CVV / CVC kodlari
CVV_PATTERN = (
    r"(\b(?:cvv|cvc|güvenlik kodu)"
    r"(?:m)?\s*[:=]?\s*)"
    r"(\d{3,4})(?!\d)"
)


# Acikca belirtilen parolalar
PASSWORD_PATTERN = (
    r"(\b(?:şifre|şifrem|parola|parolam|password)"
    r"\s*[:=]\s*)"
    r"([^\s,;]+)"
)


def mask_sensitive_text(text: str) -> str:

    if not isinstance(text, str):
        return ""

    masked = text

    masked = re.sub(
        OTP_PATTERN,
        lambda m: m.group(1) + "[OTP]",
        masked,
        flags=re.IGNORECASE
    )

    masked = re.sub(
        CVV_PATTERN,
        lambda m: m.group(1) + "[CVV]",
        masked,
        flags=re.IGNORECASE
    )

    masked = re.sub(
        PASSWORD_PATTERN,
        lambda m: m.group(1) + "[PASSWORD]",
        masked,
        flags=re.IGNORECASE
    )

    for pattern, replacement in PATTERNS:

        masked = re.sub(
            pattern,
            replacement,
            masked,
            flags=re.IGNORECASE
        )

    return masked


def mask_history(history: list) -> list:

    return [
        {
            **message,
            "content": mask_sensitive_text(
                message.get("content", "")
            )
        }
        for message in history
    ]
