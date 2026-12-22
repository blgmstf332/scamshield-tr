import re

import streamlit as st


LABEL_CONFIG = {
    "normal": {
        "icon": "✅",
        "title": "Normal mesaj",
        "style": "normal",
        "background": "#102e29",
        "color": "#86efac",
    },
    "spam": {
        "icon": "⚠️",
        "title": "Spam / ticari mesaj",
        "style": "spam",
        "background": "#352a16",
        "color": "#fcd34d",
    },
    "phishing": {
        "icon": "🚨",
        "title": "Phishing şüphesi",
        "style": "phishing",
        "background": "#371d2b",
        "color": "#fda4af",
    },
}

VERDICT_CONFIG = {
    "high_risk": {
        "icon": "🚨",
        "title": "Yüksek risk: olası dolandırıcılık",
        "style": "phishing",
        "background": "#371d2b",
        "color": "#fda4af",
    },
    "phishing": LABEL_CONFIG["phishing"],
    "uncertain": {
        "icon": "❔",
        "title": "Belirsiz: dikkatle kontrol edin",
        "style": "uncertain",
        "background": "#1e2747",
        "color": "#a5b4fc",
    },
    "caution": {
        "icon": "⚠️",
        "title": "Dikkat: şüpheli işaretler var",
        "style": "spam",
        "background": "#352a16",
        "color": "#fcd34d",
    },
    "spam": LABEL_CONFIG["spam"],
    "promotion_likely": {
        "icon": "🏷️",
        "title": "Ticari / kampanya içeriği olabilir",
        "style": "spam",
        "background": "#352a16",
        "color": "#fcd34d",
    },
    "normal": LABEL_CONFIG["normal"],
}

CLASS_NAMES = {
    "normal": "Normal",
    "spam": "Spam / ticari",
    "phishing": "Phishing / dolandırıcılık",
}

RISK_TEXT = {
    "high": "🔴 Yüksek riskli işaretler bulundu",
    "medium": "🟠 Dikkat gerektiren işaretler bulundu",
    "low": "🟡 Zayıf risk işaretleri bulundu",
    "none": "⚪ Belirgin bir davranış işareti bulunamadı",
}

SEVERITY_ICON = {
    "high": "🔴",
    "medium": "🟠",
    "low": "🟡",
    "info": "ℹ️",
}


def _plain(text: str) -> str:
    """Kullanıcı metnini Markdown olarak yorumlanmayacak hale getirir."""
    text = str(text).replace("\n", " ")
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$:])", r"\\\1", text)


def _render_banner(config: dict, kicker: str = "MODEL SINIFLANDIRMASI", detail: str = "") -> None:
    # Banner yalnızca sabit metin ve sayılar içerir; kullanıcı girdisi
    # HTML'e eklenmez.
    detail_html = (
        f'<div style="font-size: 14px; margin-top: 10px; opacity: 0.9;">{detail}</div>'
        if detail else ""
    )
    st.html(f"""
    <div
        class="ss-result-banner ss-result-{config['style']}"
        style="
            background: {config['background']};
            color: {config['color']};
            border: 1px solid {config['color']};
            border-radius: 16px;
            padding: 28px;
            display: flex;
            align-items: center;
            gap: 24px;
        "
    >
        <div style="font-size: 36px;">
            {config['icon']}
        </div>

        <div>
            <div style="
                font-size: 12px;
                font-weight: 700;
                letter-spacing: 1.4px;
                opacity: 0.8;
                margin-bottom: 10px;
            ">
                {kicker}
            </div>

            <div style="
                font-size: 26px;
                font-weight: 700;
            ">
                {config['title']}
            </div>
            {detail_html}
        </div>
    </div>
    """)


def _render_scores(result: dict) -> None:
    scores = result.get("class_probabilities")

    if not isinstance(scores, dict):
        return

    with st.expander("Model skorları"):
        for key in ("normal", "spam", "phishing"):
            value = scores.get(key)

            if not isinstance(value, (int, float)):
                continue

            value = min(max(float(value), 0.0), 1.0)
            st.progress(value, text=f"{CLASS_NAMES[key]}: %{value * 100:.1f}")

        if result.get("probabilities_calibrated"):
            st.caption(
                "Skorlar sıcaklık ölçeklemesiyle kalibre edildi (geliştirme "
                "verisiyle). Yine de kesin dolandırıcılık olasılığı değildir."
            )
        else:
            st.caption(
                "Bu skorlar kalibre edilmemiştir; gerçek dolandırıcılık "
                "olasılığı olarak yorumlanmamalıdır."
            )

        version = result.get("model_version")
        if version:
            st.caption(f"Model sürümü: {version}")


def _render_signals(signals: dict) -> None:
    items = signals.get("signals") or []
    urls = signals.get("urls") or []
    risk_level = signals.get("risk_level")

    risk_items = [s for s in items if s.get("severity") != "info"]

    st.markdown("#### ⚠️ Mesajdaki işaretler")

    if risk_level in RISK_TEXT:
        st.write(RISK_TEXT[risk_level])

    if not risk_items:
        st.caption(
            "İşaret bulunmaması mesajın güvenli olduğu anlamına gelmez."
        )

    for item in risk_items:
        icon = SEVERITY_ICON.get(item.get("severity"), "•")

        with st.container(border=True):
            # Kullanıcı metninden gelen alanlar kaçışlanarak gösterilir
            # (HTML/Markdown yorumlanmaz).
            st.markdown(f"**{icon} {item.get('title', '')}**")

            evidence = item.get("evidence")
            if evidence:
                st.markdown(f"Mesajdaki ifade: “{_plain(evidence)}”")

            advice = item.get("advice")
            if advice:
                st.caption(advice)

    if urls:
        st.markdown("#### 🌐 Mesajdaki bağlantılar")

        for item in urls:
            with st.container(border=True):
                st.text(item.get("url", ""))

                if item.get("status") != "success":
                    st.caption(item.get("message", "Bağlantı incelenemedi."))
                    continue

                st.text(f"Alan adı: {item.get('domain', '')}")

                flags = item.get("red_flags") or []
                if flags:
                    for flag in flags:
                        st.warning(flag)
                else:
                    st.caption(
                        "Yapısal risk işareti bulunamadı. Bu, bağlantının "
                        "güvenli olduğunu göstermez."
                    )

        st.caption(
            "Bağlantılar açılmadan yalnızca yapısal olarak incelendi. "
            "Bilinen tehdit sorgusu için URL Kontrolü sayfasını kullanın."
        )


def render_analysis_result(result: dict) -> None:

    if not isinstance(result, dict):
        st.error("Analiz tamamlanamadı. Lütfen tekrar deneyin.")
        return

    signals = result.get("signals") or {}

    if result.get("status") != "success":
        st.error(
            result.get("message")
            or "Analiz tamamlanamadı. Lütfen tekrar deneyin."
        )

        # Model çalışmasa bile davranış işaretleri gösterilebilir.
        if signals.get("signals"):
            with st.container(border=True):
                st.info(
                    "Model sonucu alınamadı. Aşağıdaki işaretler yalnızca "
                    "kural tabanlı kontrolden gelmektedir."
                )
                _render_signals(signals)
        return

    label = str(result.get("label", "")).strip().lower()

    if label not in LABEL_CONFIG:
        st.warning("Sınıflandırma sonucu belirlenemedi.")
        return

    verdict = result.get("final_verdict")
    if verdict not in VERDICT_CONFIG:
        verdict = label  # eski sonuç biçimi

    scores = result.get("class_probabilities") or {}
    model_score = scores.get(label)
    model_line = f"Model sınıflandırması: {CLASS_NAMES.get(label, label)}"
    if isinstance(model_score, (int, float)):
        model_line += (
            f" (skor %{float(model_score) * 100:.1f}"
            + (", kalibre)" if result.get("probabilities_calibrated") else ", kalibre değil)")
        )

    with st.container(border=True):

        st.subheader("📋 Analiz Sonucu")

        _render_banner(
            VERDICT_CONFIG[verdict],
            kicker="GENEL DEĞERLENDİRME",
            detail=model_line,
        )

        if verdict == "high_risk":
            st.error(
                "**Neden yüksek risk?** Mesajda dolandırıcılıkta sık görülen "
                "bir talep var (aşağıdaki işaretlere bakın). "
                + (
                    "Model metni tek başına "
                    f"“{CLASS_NAMES.get(label, label)}” olarak sınıflandırdı; "
                    "genel değerlendirme bu talep nedeniyle yükseltildi. "
                    if label != "phishing" else ""
                )
                + "İsteği yerine getirmeden önce kurumun resmî kanalından doğrulayın."
            )
        elif verdict == "uncertain":
            reason = result.get("uncertainty_reason") or ""
            st.warning(
                "**Neden belirsiz?** "
                f"{reason} Sonucu kesin kabul etmeyin; mesajı "
                "dikkatle inceleyin."
            )
        elif verdict == "promotion_likely":
            st.warning(
                "**Neden ticari?** Model mesajı “Normal” olarak sınıflandırdı, "
                "ancak metinde indirim, kampanya veya teklif ifadeleri var. "
                "Dolandırıcılık işareti bulunmadı."
            )
        elif verdict == "caution":
            st.warning(
                "**Neden dikkat?** Model mesajı "
                f"“{CLASS_NAMES.get(label, label)}” olarak sınıflandırdı, "
                "ancak mesajda şüpheli işaretler var."
            )

        if signals.get("is_promotional"):
            st.info(
                "Ticari / kampanya içeriği görünüyor. Bu göndericiye İYS "
                "onayı vermediyseniz istenmeyen ileti olarak "
                "değerlendirebilirsiniz."
            )

        _render_scores(result)

        if signals:
            _render_signals(signals)

        st.caption(
            "Modelin tahmini kesin güvenlik garantisi değildir."
        )
