import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

DEFAULT_API_URL = "http://127.0.0.1:8000"


def get_setting(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, os.getenv(name, default)))
    except (FileNotFoundError, KeyError):
        return os.getenv(name, default)


def main() -> None:
    st.set_page_config(
        page_title="Müşteri Yorum Analizi",
        page_icon="💬",
        layout="centered",
    )
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(ellipse at 50% 0%, #dceeff 0, transparent 52%),
                #f5f9ff;
        }
        [data-testid="stHeader"] {
            background: rgba(245, 249, 255, 0.82);
        }
        .stApp h1 {
            color: #155eef !important;
        }
        [data-testid="stTextArea"] textarea {
            border: 1px solid #b8d4ff;
            border-radius: 12px;
            background: #ffffff;
        }
        [data-testid="stTextArea"] textarea:focus {
            border-color: #3478f6;
            box-shadow: 0 0 0 2px rgba(52, 120, 246, 0.18);
        }
        .stButton > button {
            border: 0;
            border-radius: 10px;
            background: linear-gradient(100deg, #155eef, #3787f6);
            color: #ffffff;
            font-weight: 600;
        }
        .stButton > button:hover {
            border: 0;
            background: linear-gradient(100deg, #124fc9, #216bd4);
            color: #ffffff;
        }
        [data-testid="stMetric"] {
            padding: 1rem;
            border: 1px solid #d4e4ff;
            border-radius: 12px;
            background: #ffffff;
        }
        [data-testid="stProgress"] > div > div > div {
            background-color: #3478f6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("💬 AI Destekli Müşteri Yorum Analizi")
    st.write("Bir müşteri yorumunun duygu durumunu anında analiz edin.")

    api_url = get_setting("API_URL", DEFAULT_API_URL).rstrip("/")
    api_key = get_setting("API_KEY")
    review = st.text_area(
        "Müşteri yorumu",
        placeholder="Örnek: Ürün çok kaliteli, hızlı teslimat için teşekkürler!",
        max_chars=5_000,
        height=160,
    )

    if st.button("Yorumu analiz et", type="primary", use_container_width=True):
        if not review.strip():
            st.warning("Lütfen analiz etmek için bir yorum girin.")
            return
        if not api_key:
            st.error("API_KEY ayarlanmamış. .env veya Streamlit secrets yapılandırmasını kontrol edin.")
            return

        try:
            response = requests.post(
                f"{api_url}/analyze",
                json={"text": review},
                headers={"X-API-Key": api_key},
                timeout=(5, 120),
            )
        except requests.RequestException:
            st.error("Analiz API'sine bağlanılamadı. API adresini ve sunucunun çalıştığını kontrol edin.")
            return

        if response.status_code == 401:
            st.error("API anahtarı geçersiz. Yapılandırmadaki API_KEY değerini kontrol edin.")
            return
        if not response.ok:
            st.error(f"Analiz başarısız oldu (HTTP {response.status_code}).")
            return

        result = response.json()
        sentiment = result["sentiment"].lower()
        labels = {
            "positive": ("Pozitif 😊", "success"),
            "negative": ("Negatif 🙁", "error"),
            "neutral": ("Nötr 😐", "info"),
        }
        label, display = labels.get(sentiment, (sentiment.title(), "info"))
        getattr(st, display)(f"Sonuç: **{label}**")
        st.metric("Güven skoru", f"{result['confidence']:.1%}")

        with st.expander("Tüm sınıf skorları"):
            for name, score in sorted(
                result["scores"].items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                st.write(f"{name.title()}: {score:.1%}")
                st.progress(score)


if __name__ == "__main__":
    main()
