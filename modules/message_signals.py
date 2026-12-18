"""ScamShield TR - mesaj davranış sinyalleri.

Bu modül mesaj metninde dolandırıcılıkta sık görülen *istenen eylemleri*
(kod/şifre paylaşma, uzaktan erişim uygulaması kurma, ön ödeme, IBAN'a
para gönderme vb.) ve mesajdaki bağlantıların yapısal risklerini bulur.

Önemli sınırlar:
- BERTurk etiketini DEĞİŞTİRMEZ. Sonuç, model kararına paralel gösterilen
  ayrı bir uyarı katmanıdır (handoff 3.1-D, 3.4, 8.1).
- Kurallar elle yazılmıştır; bağımsız bir doğrulama kümesinde ölçülmemiş
  ve 120 mesajlık challenge seti üzerinde ayarlanmamıştır.
- Bağlantılar ziyaret edilmez ve dış servise gönderilmez; yalnızca
  `modules.url_analysis.analyze_url` ile yapısal olarak incelenir.
"""

from __future__ import annotations

import re
from typing import Any

from modules.url_analysis import analyze_url


SIGNALS_VERSION = "MESSAGE_SIGNALS_V1"

MAX_TEXT_LENGTH = 20_000
MAX_URLS = 10

SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3}

URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "cutt.ly", "rb.gy", "is.gd",
    "goo.gl", "ow.ly", "shorturl.at", "s.id", "t.ly", "tiny.cc",
    "rebrand.ly", "bl.ink", "short.io", "v.gd", "lnkd.in", "buff.ly",
    "qr.net", "trib.al",
})


# ---------------------------------------------------------
# 1. Metin normalizasyonu
# ---------------------------------------------------------

# Her karakter tek karaktere eşlenir; böylece katlanmış metindeki
# konumlar orijinal metindeki konumlarla birebir aynı kalır.
_FOLD_TABLE = str.maketrans({
    "İ": "i", "I": "ı",
    "ş": "s", "Ş": "s", "ı": "i", "ğ": "g", "Ğ": "g",
    "ü": "u", "Ü": "u", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c",
    "â": "a", "Â": "a", "î": "i", "Î": "i", "û": "u", "Û": "u",
    "’": "'", "‘": "'",
})


def _fold(text: str) -> str:
    """Türkçe karakterleri ASCII'ye katlar ve küçük harfe çevirir.

    WhatsApp/SMS mesajlarında sık görülen Türkçe karaktersiz yazımı
    ("sifre", "paylas") da aynı kurallarla yakalamak içindir.
    """
    folded = text.translate(_FOLD_TABLE)
    out = []
    for ch in folded:
        low = ch.lower()
        out.append(low if len(low) == 1 else ch)
    folded = "".join(out)
    # İkinci geçiş: lower() sonrası oluşan Türkçe karakterleri de katla.
    return folded.translate(_FOLD_TABLE)


def _sentences(folded: str) -> list[tuple[int, int]]:
    """Katlanmış metni cümle aralıklarına böler (başlangıç, bitiş)."""
    spans = []
    start = 0
    for match in re.finditer(r"[.!?\n]+(?=\s|$)|\n+", folded):
        end = match.end()
        if folded[start:end].strip():
            spans.append((start, end))
        start = end
    if folded[start:].strip():
        spans.append((start, len(folded)))
    return spans


# ---------------------------------------------------------
# 2. Kalıplar (katlanmış metin üzerinde çalışır)
# ---------------------------------------------------------

# Olumlu emir / gereklilik / rica kipleri. Olumsuz biçimler
# ("paylasmayin", "iletmeyiniz") kelime sınırı nedeniyle eşleşmez.
_REQUEST = (
    r"(?:"
    r"paylas(?:in|iniz)?|ilet(?:in|iniz)?|gonder(?:in|iniz(?=\s*(?:[.!,;:]|$)))?|"
    r"soyle(?:yin|yiniz)?|bildir(?:in|iniz)|yaz(?:in|iniz)|"
    r"gir(?:in|iniz)|ver(?:in|iniz)|okut(?:un|unuz)?|"
    r"(?:paylas|ilet|gonder|soyle|gir|ver|yaz|okut|bildir)m[ae]n(?:iz)?\s+gerek\w*|"
    r"(?:atar|gonderir|iletir|soyler|yazar|verir|okur|atabilir|gonderebilir|"
    r"iletebilir|soyleyebilir)\s*m[iu]s[iu]n(?:iz)?|"
    r"bana\s+(?:at|gonder|ilet|soyle|yaz)|"
    r"(?:yaz|at|paylas)sana|(?:ver|gonder|soyle|ilet)sene"
    r")\b"
)

_VERIFY = (
    r"(?:dogrula(?:yin|yiniz)?|guncelle(?:yin|yiniz)?|onayla(?:yin|yiniz)?|"
    r"(?:dogrula|guncelle|onayla)m[ae]n(?:iz)?\s+gerek\w*)\b"
)

_PROMO_CODE = re.compile(
    r"\b(?:indirim|kupon|promosyon|kampanya|posta|hediye|referans|davet)\s+kod\w*"
)

_SECRET = re.compile(
    r"\b(?:sifre\w*|parola\w*|pin\b|otp\w*|cvv\w*|cvc\w*|"
    r"kod(?:u|unu|unuzu|unuz|lari|larini|unuzun)?\b)"
)

_PII = re.compile(
    r"\b(?:kimlik\s+(?:numara|no|bilgi)\w*|kimlig(?:inizi|ini)\b|"
    r"tc\s*(?:kimlik|no)\w*|kart\s+(?:bilgi|numara|no)\w*|"
    r"hesap\s+bilgi\w*|banka\s+bilgi\w*|kisisel\s+bilgi\w*|"
    r"giris\s+bilgi\w*|kullanici\s+adi\w*|"
    r"bilgi(?:ler)?(?:inizi|ini)\b|adres(?:inizi|ini|\s+bilgi\w*)\b)"
)

_CARD = re.compile(
    r"\b(?:kart\s+(?:bilgi|numara|no|sifre)\w*|cvv\w*|cvc\w*|"
    r"son\s+kullanma\s+tarih\w*)"
)

_REMOTE_ACCESS = re.compile(
    r"\b(?:anydesk|any\s+desk|teamviewer|team\s+viewer|quicksupport|"
    r"quick\s+support|rustdesk|supremo|ultraviewer|airdroid|"
    r"uzaktan\s+(?:erisim|baglanti|destek|kontrol)\w*|"
    r"ekran\s+paylasim\w*)"
)

_PAY = re.compile(
    r"\b(?:ode(?:yin|yiniz)|odeme\s+yap(?:in|iniz)|yatir(?:in|iniz)|"
    r"havale\s+(?:edin|ediniz|yap\w*)|eft\s+yap\w*|"
    r"transfer\s+(?:edin|ediniz)|gonder(?:in|iniz(?=\s*(?:[.!,;:]|$)))|"
    r"(?:ode|yatir|gonder|havale\s+et|transfer\s+et)m[ae]n(?:iz)?\s+gerek\w*|"
    r"(?:on\s+)?odeme\s+yap\w*|odeyerek|yatirarak|gondererek|"
    r"ode|yatir|gonder|yolla(?:yin|yiniz)?|havale\s+et|at|"
    r"(?:odenmesi|yatirilmasi|gonderilmesi)\s+gerek\w*|"
    r"(?:atar|gonderir|yatirir|yollar)\s*m[iu]s[iu]n(?:iz)?)\b"
)

_MONEY = re.compile(
    r"(?:\b\d[\d.,]*\s*(?:tl|try|lira)\b|₺|\bucret\w*|\bbedel\w*|"
    r"\bmasraf\w*|\bpara(?:yi|nizi|si|sini)?\b|\biban\w*|\bdepozito\w*|"
    r"\bkomisyon\w*|\bvergi\w*|\bodeme\w*)"
)

_UPFRONT_FEE = re.compile(
    r"\b(?:on\s+odeme\w*|kayit\s+ucret\w*|dosya\s+ucret\w*|"
    r"teslimat\s+(?:ucret|bedel)\w*|gumruk\w*|islem\s+ucret\w*|"
    r"aktivasyon\s+ucret\w*|hizmet\s+bedel\w*|onay\s+ucret\w*|"
    r"kargo\s+(?:ucret|bedel)\w*|sigorta\s+bedel\w*|"
    r"(?:teslim|kargo|gonderi|paket|gumruk|basvuru|kayit|odul|kredi|is|"
    r"ise\s+giris|burs)\w*\s+icin\s+(?:\w+\s+){0,2}(?:ucret|bedel|masraf)\w*|"
    r"once\b[^.!?\n]{0,60}\b(?:ucret|odeme|bedel|para)\w*)"
)

_IBAN_RAW = re.compile(r"(?i)\bTR(?:[\s-]*\d){24}\b")

_URGENCY = re.compile(
    r"\b(?:hemen|acil\w*|derhal|ivedi\w*|bugun\s+icinde|"
    r"son\s+\d+\s+(?:saat|dakika|gun)|"
    r"\d+\s+(?:saat|dakika)\s+i[cç](?:inde|erisinde)|"
    r"aksi\s+(?:halde|takdirde)|yoksa)\b"
)

_THREAT = re.compile(
    r"\b(?:askiya\s+alin\w*|bloke\w*|kapatil\w*|kapanacak\w*|"
    r"iptal\s+edil\w*|icra\w*|haciz\w*|dava\w*|sorusturma\w*|"
    r"yasal\s+islem\w*|cezai?\b|ceza\w*|suresi\s+dol\w*|engellen\w*|"
    r"teslim\s+edilemedi\w*|iade\s+edilecek\w*|gumrukte\s+takil\w*|"
    r"supheli\s+islem\w*)"
)

_PRIZE = re.compile(
    r"\b(?:kazandiniz|kazandin|odul\w*|ikramiye\w*|cekilis\w*|"
    r"hediye\s+(?:ceki|kart)\w*|garanti\s+kazanc\w*|"
    r"yuksek\s+kazanc\w*|pasif\s+gelir\w*)"
)

_BETTING = re.compile(
    r"\b(?:bahis\w*|casino\w*|kumar\w*|freespin\w*|free\s+spin\w*|"
    r"deneme\s+bonus\w*|slot\s+oyun\w*|canli\s+bahis\w*)"
)

_PRETEXT = re.compile(
    r"\b(?:yeni\s+numara(?:m|mi|mdir|m\s+bu)?\b|numaram\s+degisti|"
    r"hattim\s+(?:arizalandi|kapandi|bozuldu)|telefonum\s+bozuldu|"
    r"bu\s+numaramdan|bu\s+numarami\s+kaydet\w*)"
)

_CLICK = re.compile(
    r"\b(?:tikla\w*|linke\b|linkten\b|baglantiya\b|baglantidan\b|"
    r"giris\s+yap(?:in|iniz)\b|adres\w*\s+guncelle\w*)"
)

# Tamamlanmış işlem bildirimi (bilgi amaçlı; risk değildir).
_TRANSACTION = re.compile(
    r"\b(?:hesabiniza\s+(?:gec\w*|yatiril\w*|aktaril\w*)|"
    r"tarafindan\s+gonderilen|islem\w*\s+(?:basariyla\s+)?tamamlan\w*|"
    r"odemeniz\s+(?:alin|gerceklesti)\w*|harcama\s+yapil\w*|"
    r"kartinizdan\s+\d[\d.,]*\s*(?:tl|try))"
)

_PROMOTION = re.compile(
    r"(?:\bindirim\w*|\bkampanya\w*|%\s?\d+|\b\d+\s?%|\bfirsat\w*|"
    r"\bkupon\w*|\bozel\s+fiyat\w*|\bkacirma\w*|\bsepette\b|"
    r"\bucretsiz\s+kargo\b|"
    r"\b\d+\s+al\s+\d+\s+ode\b|\b\w+\s+ozel\s+(?:indirim|fiyat|firsat)\w*|"
    r"\b(?:hafta\s*sonu|yilbasi|bayram)\w*\s+ozel\b|"
    r"\bret\s+icin\b|\blisteden\s+cik\w*|\byeni\s+sezon\b|"
    r"\bsize\s+ozel\b|\b(?:sadece|yalnizca)\s+\d|\bsatista\w*|"
    r"\bbulten\w*|\berken\s+kayit\w*|\byeni\s+(?:urun|model|koleksiyon)\w*)"
)

_URL = re.compile(
    r"(?i)(?<![@\w.-])(?:"
    r"(?:https?|hxxps?)://[^\s<>\"'()]+|"
    r"www\.[^\s<>\"'()]+|"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|net|org|tr|info|xyz|top|ly|io|co|me|site|online|click|link|"
    r"app|biz|shop|live|cc|gl|at|gd|id|in|us|eu|ru|cn|club|vip|icu|buzz|"
    r"cfd|sbs|lat|store|website|space|fun|pw|tk|ml|ga|cf|gq|ws|to)"
    r"(?:/[^\s<>\"'()]*)?"
    r")"
)


# ---------------------------------------------------------
# 3. Yardımcılar
# ---------------------------------------------------------

def _evidence(text: str, start: int, end: int) -> str:
    snippet = text[start:end].strip()
    return snippet[:160]


def _sentence_hits(
    text: str,
    folded: str,
    noun: re.Pattern,
    verb: re.Pattern | str,
    ignore: re.Pattern | None = None,
) -> str | None:
    """Aynı cümlede `noun` ve `verb` birlikte geçiyorsa cümleyi döndürür."""
    verb_re = re.compile(verb) if isinstance(verb, str) else verb
    for start, end in _sentences(folded):
        sentence = folded[start:end]
        if ignore is not None:
            sentence = ignore.sub(lambda m: " " * len(m.group()), sentence)
        if noun.search(sentence) and verb_re.search(sentence):
            return _evidence(text, start, end)
    return None


def _first(text: str, folded: str, pattern: re.Pattern) -> str | None:
    match = pattern.search(folded)
    if match is None:
        return None
    return _evidence(text, match.start(), match.end())


def _signal(code: str, severity: str, title: str, advice: str, evidence: str) -> dict:
    return {
        "code": code,
        "severity": severity,
        "title": title,
        "advice": advice,
        "evidence": evidence,
    }


def extract_urls(text: str) -> list[str]:
    """Mesajdaki bağlantıları (şemasız alan adları dahil) sırayla çıkarır."""
    if not isinstance(text, str):
        return []

    urls = []
    seen = set()
    for match in _URL.finditer(text[:MAX_TEXT_LENGTH]):
        url = match.group().rstrip(".,;:!?'\")]}")
        if not url or url.lower() in seen:
            continue
        seen.add(url.lower())
        urls.append(url)
        if len(urls) >= MAX_URLS:
            break
    return urls


def _analyze_message_url(url: str) -> dict[str, Any]:
    """Bir bağlantıyı ziyaret etmeden yapısal olarak inceler."""
    candidate = re.sub(r"(?i)^hxxp", "http", url)
    structural = analyze_url(candidate)

    if structural.get("status") != "success":
        return {
            "url": url,
            "status": "error",
            "domain": None,
            "red_flags": [],
            "is_shortener": False,
            "message": structural.get("message", "URL incelenemedi."),
        }

    domain = structural["domain"].lower().rstrip(".")
    bare = domain[4:] if domain.startswith("www.") else domain
    is_shortener = bare in URL_SHORTENERS

    red_flags = list(structural["red_flags"])
    if is_shortener:
        red_flags.append(
            "Kısaltılmış bağlantı: gerçek hedef adres görünmüyor."
        )

    return {
        "url": url,
        "status": "success",
        "domain": domain,
        "red_flags": red_flags,
        "is_shortener": is_shortener,
    }


# ---------------------------------------------------------
# 4. Ana fonksiyon
# ---------------------------------------------------------

def detect_signals(text: str) -> dict[str, Any]:
    """Mesajdaki davranış ve bağlantı sinyallerini döndürür.

    Dönüş:
        {
          "version": str,
          "risk_level": "none" | "low" | "medium" | "high",
          "signals": [ {code, severity, title, advice, evidence}, ... ],
          "urls": [ {url, status, domain, red_flags, is_shortener}, ... ],
          "is_promotional": bool,
        }
    """
    if not isinstance(text, str):
        raise TypeError("Girdi metin olmalıdır.")

    text = text[:MAX_TEXT_LENGTH]
    folded = _fold(text)

    if len(folded) != len(text):
        # Konum eşlemesi bozulduysa kanıtı katlanmış metinden al.
        text = folded

    signals: list[dict] = []

    # A) Kod / şifre paylaşma talebi
    hit = _sentence_hits(text, folded, _SECRET, _REQUEST, ignore=_PROMO_CODE)
    if hit:
        signals.append(_signal(
            "SHARE_CODE_OR_PASSWORD", "high",
            "Doğrulama kodu veya şifre isteniyor",
            "Bankalar, kurumlar ve müşteri hizmetleri kod veya şifre istemez. "
            "Kodu kimseyle paylaşmayın.",
            hit,
        ))

    # B) Uzaktan erişim uygulaması
    hit = _first(text, folded, _REMOTE_ACCESS)
    if hit:
        signals.append(_signal(
            "REMOTE_ACCESS_APP", "high",
            "Uzaktan erişim uygulaması kurdurma",
            "Tanımadığınız kişilerin isteğiyle uzaktan erişim uygulaması "
            "kurmayın; cihazınızın kontrolünü ele geçirebilirler.",
            hit,
        ))

    # C) Ön ödeme / ücret talebi
    pay_hit = _sentence_hits(text, folded, _MONEY, _PAY)
    fee_hit = _sentence_hits(text, folded, _UPFRONT_FEE, _PAY)
    if fee_hit is None:
        # "Teslimat ücretini hemen ödeyin" gibi; ödeme fiili başka cümlede
        # olsa da ön ödeme kalıbı + ödeme fiili birlikte varsa yakala.
        if _UPFRONT_FEE.search(folded) and _PAY.search(folded):
            fee_hit = _first(text, folded, _UPFRONT_FEE)

    if fee_hit:
        signals.append(_signal(
            "UPFRONT_FEE", "high",
            "Önceden ücret / ödeme isteniyor",
            "Kargo, iş başvurusu, ödül veya kredi için önceden ücret istenmesi "
            "yaygın bir dolandırıcılık yöntemidir. Kurumu resmî kanalından arayın.",
            fee_hit,
        ))
    elif pay_hit:
        has_iban = bool(_IBAN_RAW.search(text)) or "iban" in folded
        signals.append(_signal(
            "SEND_MONEY_OR_IBAN",
            "high" if has_iban else "low",
            "IBAN'a para gönderme talebi" if has_iban else "Ödeme talebi",
            "Ödemeyi yalnızca kurumun resmî uygulaması veya sitesi üzerinden "
            "yapın; şahıs hesabına para göndermeyin.",
            pay_hit,
        ))

    # D) Kişisel / kart bilgisi talebi
    pii_hit = _sentence_hits(
        text, folded, _PII, f"(?:{_REQUEST}|{_VERIFY})"
    ) or _sentence_hits(
        text, folded, _SECRET, _VERIFY, ignore=_PROMO_CODE
    )
    card_hit = _sentence_hits(
        text, folded, _CARD, f"(?:{_REQUEST}|{_VERIFY})"
    )
    if pii_hit:
        signals.append(_signal(
            "SHARE_PII", "high" if card_hit else "medium",
            "Kişisel, kart veya hesap bilgisi isteniyor",
            "Bilgilerinizi mesajdaki bağlantı veya kişi yerine kurumun "
            "resmî uygulamasından kontrol edin.",
            pii_hit,
        ))

    # E) Yasa dışı bahis
    hit = _first(text, folded, _BETTING)
    if hit:
        signals.append(_signal(
            "ILLEGAL_BETTING", "high",
            "Bahis / kumar yönlendirmesi",
            "Bonus veya freespin vaadiyle yapılan bahis yönlendirmeleri "
            "yasa dışı ve dolandırıcılık riski taşır.",
            hit,
        ))

    # F) Ödül / kazanç vaadi
    hit = _first(text, folded, _PRIZE)
    if hit:
        signals.append(_signal(
            "PRIZE_OR_PROFIT", "low",
            "Ödül veya kazanç vaadi",
            "Katılmadığınız çekiliş veya garanti kazanç vaatlerine güvenmeyin.",
            hit,
        ))

    # G) Tehdit / korku
    hit = _first(text, folded, _THREAT)
    if hit:
        signals.append(_signal(
            "THREAT_OR_FEAR", "low",
            "Tehdit veya korku dili",
            "Hesap kapatma, icra, ceza gibi ifadeleri kurumun resmî "
            "kanalından doğrulayın.",
            hit,
        ))

    # H) Aciliyet
    hit = _first(text, folded, _URGENCY)
    if hit:
        signals.append(_signal(
            "URGENCY", "low",
            "Acele ettirme",
            "Acele ettiren mesajlarda işlem yapmadan önce durup doğrulayın.",
            hit,
        ))

    # I) Tanıdık taklidi / yeni numara
    hit = _first(text, folded, _PRETEXT)
    if hit:
        signals.append(_signal(
            "NEW_NUMBER_PRETEXT", "low",
            "Yeni numara / tanıdık taklidi olabilir",
            "Kişiyi bildiğiniz eski numarasından arayarak doğrulayın.",
            hit,
        ))

    # J) Bağlantılar
    urls = [_analyze_message_url(url) for url in extract_urls(text)]
    if urls:
        click_hit = _first(text, folded, _CLICK)
        signals.append(_signal(
            "CONTAINS_LINK", "low",
            "Mesajda bağlantı var",
            "Bağlantıya tıklamak yerine kurumun resmî uygulamasını veya "
            "adresini kendiniz açın.",
            click_hit or urls[0]["url"],
        ))

    for item in urls:
        if item["red_flags"]:
            signals.append(_signal(
                "SUSPICIOUS_URL_STRUCTURE", "medium",
                "Bağlantıda yapısal risk işareti",
                "; ".join(item["red_flags"]),
                item["url"][:160],
            ))

    # K) Ticari / promosyon dili (risk değil, bilgi)
    promo_hit = _first(text, folded, _PROMOTION)
    is_promotional = promo_hit is not None
    if is_promotional:
        signals.append(_signal(
            "PROMOTIONAL_LANGUAGE", "info",
            "Ticari / kampanya dili",
            "Bu göndericiye İYS onayı vermediyseniz istenmeyen ileti olarak "
            "değerlendirebilirsiniz.",
            promo_hit,
        ))

    transaction_hit = _first(text, folded, _TRANSACTION)
    is_transaction_notice = transaction_hit is not None and not any(
        s["severity"] in ("medium", "high") for s in signals
    )
    if is_transaction_notice:
        signals.append(_signal(
            "TRANSACTION_NOTICE", "info",
            "İşlem bildirimi gibi görünüyor",
            "Tamamlanmış bir işlemi bildiriyor ve sizden bir eylem istemiyor. "
            "Şüpheniz varsa bankanızın uygulamasından kontrol edin.",
            transaction_hit,
        ))

    return {
        "version": SIGNALS_VERSION,
        "is_transaction_notice": is_transaction_notice,
        "risk_level": _combine(signals),
        "signals": signals,
        "urls": urls,
        "is_promotional": is_promotional,
    }


def _combine(signals: list[dict]) -> str:
    """Sinyallerden kaba bir uyarı düzeyi üretir (kalibre edilmemiştir)."""
    severities = [s["severity"] for s in signals]

    if "high" in severities:
        return "high"

    codes = {s["code"] for s in signals}

    # Ödül / garanti kazanç vaadi + ödeme talebi: klasik ön ödeme dolandırıcılığı.
    if {"PRIZE_OR_PROFIT", "SEND_MONEY_OR_IBAN"} <= codes:
        return "high"
    context = codes & {
        "CONTAINS_LINK", "THREAT_OR_FEAR", "URGENCY",
        "SUSPICIOUS_URL_STRUCTURE",
    }

    if "medium" in severities:
        # Örn. "Bilgilerinizi doğrulayın" + bağlantı veya tehdit.
        if "SHARE_PII" in codes and context:
            return "high"
        return "medium"

    lows = [s for s in signals if s["severity"] == "low"]
    if "CONTAINS_LINK" in codes and codes & {"THREAT_OR_FEAR", "URGENCY"}:
        return "medium"
    if len(lows) >= 3:
        return "medium"
    if lows:
        return "low"
    return "none"
