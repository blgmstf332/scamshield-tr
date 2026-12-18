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


def _render_banner(config: dict) -> None:
    # Banner yalnızca sabit metin içerir; kullanıcı girdisi HTML'e eklenmez.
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
                MODEL SINIFLANDIRMASI
            </div>

            <div style="
                font-size: 26px;
                font-weight: 700;
            ">
                {config['title']}
            </div>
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

    config = LABEL_CONFIG[label]

    with st.container(border=True):

        st.subheader("📋 Analiz Sonucu")

        _render_banner(config)

        if result.get("model_signal_conflict"):
            st.error(
                "**Dikkat:** Model bu mesajı "
                f"“{CLASS_NAMES.get(label, label)}” olarak sınıflandırdı, "
                "ancak mesajda dolandırıcılıkta sık görülen yüksek riskli "
                "talepler var. Mesajdaki isteği yerine getirmeden önce "
                "kurumun resmî kanalından doğrulayın."
            )

        if result.get("is_uncertain"):
            reason = result.get("uncertainty_reason") or ""
            st.warning(
                "**Model kararsız.** "
                f"{reason} Sonucu kesin kabul etmeyin; mesajı "
                "dikkatle inceleyin."
            )

        if label == "spam" or signals.get("is_promotional"):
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
