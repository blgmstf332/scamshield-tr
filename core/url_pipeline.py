
from modules.url_analysis import analyze_url
from modules.safe_browsing import check_url_reputation


def analyze_url_full(
    url: str,
    use_reputation: bool = False
) -> dict:

    # 1. Yapisal analiz
    structural = analyze_url(url)

    if structural["status"] != "success":
        return structural

    # 2. Google Safe Browsing sorgulamasi
    reputation = {
        "status": "skipped",
        "reputation_checked": False,
        "threat_found": None,
        "threat_types": [],
    }

    if use_reputation:
        reputation = check_url_reputation(url)

    # 3. Birlesik risk degerlendirmesi

    if reputation.get("threat_found") is True:

        risk_level = "high"
        verdict = "Bilinen tehdit tespit edildi."

    elif structural["flag_count"] > 0:

        risk_level = "medium"
        verdict = "Yapısal risk işaretleri tespit edildi."

    elif reputation.get("reputation_checked"):

        risk_level = "low"
        verdict = (
            "Belirgin risk işareti veya bilinen "
            "tehdit eşleşmesi bulunamadı."
        )

    else:

        risk_level = "unknown"
        verdict = (
            "Yapısal risk işareti bulunamadı. "
            "Tehdit sorgulaması tamamlanmadı."
        )

    # 4. Standart sonuc

    return {
        "status": "success",
        "analysis_type": "HYBRID_URL_ANALYSIS",
        "domain": structural["domain"],
        "risk_level": risk_level,
        "verdict": verdict,
        "red_flags": structural["red_flags"],
        "structural_analysis": structural,
        "reputation_analysis": reputation,
        "disclaimer": (
            "Bu analiz bağlantının kesinlikle "
            "güvenli olduğunu garanti etmez."
        ),
    }
