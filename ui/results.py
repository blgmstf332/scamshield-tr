
import streamlit as st


def render_analysis_result(result: dict) -> None:

    if result.get("status") != "success":
        st.error("Analiz tamamlanamadı. Lütfen tekrar deneyin.")
        return

    label = str(result.get("label", "")).strip().lower()

    configurations = {
        "normal": {
            "icon": "✅",
            "title": "Normal mesaj",
            "style": "normal",
            "background": "#102e29",
            "color": "#86efac",
        },
        "spam": {
            "icon": "⚠️",
            "title": "Spam mesaj",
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

    if label not in configurations:
        st.warning("Sınıflandırma sonucu belirlenemedi.")
        return

    config = configurations[label]

    with st.container(border=True):

        st.subheader("📋 Analiz Sonucu")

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

        st.caption(
            "Modelin tahmini kesin güvenlik garantisi değildir."
        )
