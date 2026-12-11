
import re
import ipaddress
from urllib.parse import urlsplit


def analyze_url(url: str) -> dict:

    if not isinstance(url, str):
        return {"status": "error", "message": "Geçersiz girdi."}

    url = url.strip()

    if not url or len(url) > 4096:
        return {"status": "error", "message": "Geçersiz URL uzunluğu."}

    if any(c.isspace() or ord(c) < 32 for c in url) or "\\" in url:
        return {"status": "error", "message": "Geçersiz URL karakteri."}

    scheme_inferred = False

    if "://" not in url:
        url = "https://" + url
        scheme_inferred = True

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port

        if parsed.scheme not in ("http", "https") or not hostname:
            raise ValueError("Geçersiz URL")

        domain = hostname.encode("idna").decode("ascii")

        try:
            ipaddress.ip_address(hostname)
            is_ip = True
        except ValueError:
            is_ip = False

        if not is_ip:
            parts = domain.rstrip(".").split(".")

            if len(parts) < 2 or not all(
                re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", part)
                for part in parts
            ):
                raise ValueError("Geçersiz alan adı")

    except (ValueError, UnicodeError):
        return {"status": "error", "message": "Geçersiz URL formatı."}

    red_flags = []

    # 1. Şifrelenmemiş bağlantı
    if parsed.scheme == "http":
        red_flags.append("HTTPS kullanılmıyor.")

    # 2. IP adresi
    if is_ip:
        red_flags.append("Alan adı yerine IP adresi kullanılıyor.")

    # 3. Kullanıcı bilgisi
    if parsed.username is not None or parsed.password is not None:
        red_flags.append("URL, yanıltıcı olabilecek kullanıcı bilgisi içeriyor.")

    # 4. Punycode
    if any(part.startswith("xn--") for part in domain.split(".")):
        red_flags.append("Uluslararası alan adı (Punycode) tespit edildi.")

    # 5. Uzun URL
    if len(url) > 200:
        red_flags.append("URL olağan dışı uzun.")

    # 6. Standart dışı port
    expected_port = 443 if parsed.scheme == "https" else 80

    if port is not None and port != expected_port:
        red_flags.append("Standart dışı port kullanılıyor.")

    # 7. Sonuç
    return {
        "status": "success",
        "domain": domain,
        "scheme": parsed.scheme,
        "scheme_inferred": scheme_inferred,
        "url_length": len(url),
        "is_ip": is_ip,
        "red_flags": red_flags,
        "flag_count": len(red_flags),
        "result": (
            "İncelenmeli"
            if red_flags
            else "Belirgin yapısal risk işareti bulunamadı"
        ),
        "reputation_checked": False,
        "analysis_type": "STATIC_URL_ANALYSIS"
    }
