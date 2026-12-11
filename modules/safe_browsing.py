
import os
import time
import hashlib

from urllib.request import urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError

from google.protobuf import (
    descriptor_pb2,
    descriptor_pool,
    message_factory,
    duration_pb2,
)
from google.protobuf.message import DecodeError

from modules.url_analysis import analyze_url


ENDPOINT = "https://safebrowsing.googleapis.com/v5/urls:search"

THREAT_TYPES = {
    1: "MALWARE",
    2: "SOCIAL_ENGINEERING",
    3: "UNWANTED_SOFTWARE",
    4: "POTENTIALLY_HARMFUL_APPLICATION",
}

CACHE = {}


# 1. Protobuf yanit semasi

def create_response_class():

    schema = descriptor_pb2.FileDescriptorProto()

    schema.name = "scamshield_safe_browsing.proto"
    schema.package = "scamshield"
    schema.syntax = "proto3"
    schema.dependency.append("google/protobuf/duration.proto")

    threat = schema.message_type.add()
    threat.name = "ThreatUrl"

    threat.field.add(
        name="url",
        number=1,
        label=1,
        type=9,
    )

    threat.field.add(
        name="threat_types",
        number=2,
        label=3,
        type=5,
    )

    response = schema.message_type.add()
    response.name = "SearchUrlsResponse"

    response.field.add(
        name="threats",
        number=1,
        label=3,
        type=11,
        type_name=".scamshield.ThreatUrl",
    )

    response.field.add(
        name="cache_duration",
        number=2,
        label=1,
        type=11,
        type_name=".google.protobuf.Duration",
    )

    pool = descriptor_pool.DescriptorPool()

    pool.AddSerializedFile(
        duration_pb2.DESCRIPTOR.serialized_pb
    )

    pool.Add(schema)

    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName(
            "scamshield.SearchUrlsResponse"
        )
    )


ResponseClass = create_response_class()


# 2. Standart hata yaniti

def error_result(message):

    return {
        "status": "error",
        "source": "Google Safe Browsing",
        "reputation_checked": False,
        "threat_found": None,
        "threat_types": [],
        "message": message,
    }


# 3. URL tehdit sorgulamasi

def check_url_reputation(url: str) -> dict:

    validation = analyze_url(url)

    if validation["status"] != "success":
        return error_result("Geçersiz URL.")

    key = os.getenv("SAFE_BROWSING_API_KEY", "").strip()

    if not key:
        return error_result("API anahtarı bulunamadı.")

    url = url.strip()

    if validation["scheme_inferred"]:
        url = "https://" + url

    # Fragment kismi sunucuya gonderilmez
    url = url.split("#", 1)[0]

    # Kullanici bilgisi iceren URL'leri dis servise gonderme
    from urllib.parse import urlsplit

    parsed = urlsplit(url)

    if parsed.username is not None or parsed.password is not None:
        return error_result("URL kullanıcı bilgisi içeriyor.")

    cache_key = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()

    now = time.monotonic()

    # Suresi dolan kayitlari temizle
    for item in list(CACHE):
        if CACHE[item][0] <= now:
            CACHE.pop(item, None)

    if cache_key in CACHE:
        return {
            **CACHE[cache_key][1],
            "cached": True,
        }

    params = urlencode({
        "key": key,
        "urls": url,
    })

    try:

        with urlopen(
            ENDPOINT + "?" + params,
            timeout=15,
        ) as response:

            content_type = response.headers.get_content_type()

            if content_type != "application/x-protobuf":
                return error_result("Beklenmeyen API yanıt formatı.")

            raw = response.read(1024 * 1024 + 1)

        if len(raw) > 1024 * 1024:
            return error_result("API yanıtı çok büyük.")

        # Protobuf yanitini ayristir
        result = ResponseClass()
        result.ParseFromString(raw)

        if not result.HasField("cache_duration"):
            return error_result("API yanıt şeması doğrulanamadı.")

        threats = set()

        for entry in result.threats:

            for threat_id in entry.threat_types:

                threats.add(
                    THREAT_TYPES.get(
                        threat_id,
                        f"UNKNOWN_{threat_id}"
                    )
                )

        cache_seconds = (
            result.cache_duration.seconds
            + result.cache_duration.nanos / 1_000_000_000
        )

        if cache_seconds < 0:
            return error_result("Geçersiz önbellek süresi.")

        output = {
            "status": "success",
            "source": "Google Safe Browsing",
            "reputation_checked": True,
            "threat_found": bool(result.threats),
            "threat_types": sorted(threats),
            "cache_seconds": cache_seconds,
            "cached": False,
        }

        CACHE[cache_key] = (
            time.monotonic() + cache_seconds,
            output,
        )

        return output

    except HTTPError as error:
        return error_result(f"HTTP hatası: {error.code}")

    except (URLError, TimeoutError, OSError):
        return error_result("API bağlantı hatası.")

    except DecodeError:
        return error_result("Protobuf yanıtı okunamadı.")
