import csv
import io
import json
import os
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from transformers import pipeline

load_dotenv()

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORY_DB_PATH = Path(
    os.getenv(
        "HISTORY_DB_PATH",
        str(PROJECT_ROOT / "data" / "analysis_history.sqlite3"),
    )
)
ASPECT_KEYWORDS = {
    "Ürün ve kalite": (
        "ürün",
        "kalite",
        "kaliteli",
        "kalitesiz",
        "malzeme",
        "sağlam",
        "bozuk",
        "defolu",
        "product",
        "quality",
    ),
    "Fiyat ve değer": (
        "fiyat",
        "ücret",
        "pahalı",
        "ucuz",
        "değer",
        "para",
        "price",
        "cost",
        "expensive",
        "cheap",
    ),
    "Teslimat ve kargo": (
        "teslimat",
        "kargo",
        "kurye",
        "paket",
        "geç geldi",
        "hızlı geldi",
        "delivery",
        "shipping",
    ),
    "Müşteri hizmetleri": (
        "müşteri hizmet",
        "destek",
        "satıcı",
        "personel",
        "iletişim",
        "yardım",
        "service",
        "support",
        "staff",
    ),
}
SENTIMENT_DISPLAY = {
    "positive": ("Pozitif", "😊", "positive", "Yorumun genel tonu olumlu görünüyor."),
    "negative": ("Negatif", "🙁", "negative", "Yorumda olumsuz bir deneyim öne çıkıyor."),
    "neutral": ("Nötr", "😐", "neutral", "Yorumda belirgin bir olumlu ya da olumsuz ton yok."),
}


@st.cache_resource
def load_classifier() -> Any:
    return pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        top_k=None,
        truncation=True,
        max_length=512,
    )


def extract_aspect_snippets(text: str) -> dict[str, str]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if sentence.strip()
    ]
    snippets: dict[str, list[str]] = {}
    for sentence in sentences:
        normalized = sentence.casefold()
        for aspect, keywords in ASPECT_KEYWORDS.items():
            if any(keyword in normalized for keyword in keywords):
                snippets.setdefault(aspect, []).append(sentence)
    return {aspect: " ".join(matches) for aspect, matches in snippets.items()}


def normalize_prediction_groups(
    predictions: Any,
) -> list[list[dict[str, Any]]]:
    if not isinstance(predictions, list) or not predictions:
        raise RuntimeError("Duygu modeli boş veya beklenmeyen bir sonuç döndürdü.")
    if isinstance(predictions[0], dict):
        return [predictions]
    if all(
        isinstance(group, list) and all(isinstance(row, dict) for row in group)
        for group in predictions
    ):
        return predictions
    raise RuntimeError("Duygu modeli beklenmeyen bir sonuç biçimi döndürdü.")


def scores_from_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    scores = {
        str(row["label"]).lower(): float(row["score"])
        for row in rows
    }
    if not scores:
        raise RuntimeError("Duygu modeli sınıf skoru döndürmedi.")
    return scores


def result_from_scores(scores: dict[str, float]) -> dict[str, Any]:
    sentiment = max(scores, key=scores.get)
    return {
        "sentiment": sentiment,
        "confidence": scores[sentiment],
        "scores": scores,
    }


def analyze_review(classifier: Any, text: str) -> dict[str, Any]:
    aspect_snippets = extract_aspect_snippets(text)
    input_texts = [text, *aspect_snippets.values()]
    prediction_groups = normalize_prediction_groups(classifier(input_texts))
    if len(prediction_groups) != len(input_texts):
        raise RuntimeError("Duygu modeli tüm analiz metinleri için sonuç döndürmedi.")

    result = result_from_scores(scores_from_rows(prediction_groups[0]))
    result["text"] = text
    result["aspects"] = {}
    for (aspect, snippet), rows in zip(
        aspect_snippets.items(),
        prediction_groups[1:],
    ):
        aspect_result = result_from_scores(scores_from_rows(rows))
        aspect_result["snippet"] = snippet
        result["aspects"][aspect] = aspect_result
    return result


def initialize_history(db_path: Path = HISTORY_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, timeout=30)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                review TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                confidence REAL NOT NULL,
                scores_json TEXT NOT NULL,
                aspects_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_analysis_history_owner_created
            ON analysis_history (owner_id, created_at DESC)
            """
        )


def save_history(
    owner_id: str,
    result: dict[str, Any],
    db_path: Path = HISTORY_DB_PATH,
) -> None:
    with closing(sqlite3.connect(db_path, timeout=30)) as connection, connection:
        connection.execute(
            """
            INSERT INTO analysis_history (
                owner_id, created_at, review, sentiment, confidence,
                scores_json, aspects_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                owner_id,
                result["created_at"],
                result["text"],
                result["sentiment"],
                result["confidence"],
                json.dumps(result["scores"], ensure_ascii=False),
                json.dumps(result["aspects"], ensure_ascii=False),
            ),
        )


def load_history(
    owner_id: str,
    db_path: Path = HISTORY_DB_PATH,
) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(db_path, timeout=30)) as connection, connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT created_at, review, sentiment, confidence, scores_json, aspects_json
            FROM analysis_history
            WHERE owner_id = ?
            ORDER BY id DESC
            LIMIT 500
            """,
            (owner_id,),
        ).fetchall()
    history = []
    for row in rows:
        item = dict(row)
        item["scores"] = json.loads(item.pop("scores_json"))
        item["aspects"] = json.loads(item.pop("aspects_json"))
        history.append(item)
    return history


def history_csv(history: list[dict[str, Any]]) -> bytes:
    def safe_cell(value: str) -> str:
        if value.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Tarih", "Yorum", "Duygu", "Güven", "Konu analizleri"])
    for item in history:
        aspect_summary = "; ".join(
            f"{name}: {detail['sentiment']} ({detail['confidence']:.1%})"
            for name, detail in item["aspects"].items()
        )
        writer.writerow(
            [
                safe_cell(item["created_at"]),
                safe_cell(item["review"]),
                safe_cell(item["sentiment"]),
                f"{item['confidence']:.1%}",
                safe_cell(aspect_summary),
            ]
        )
    return output.getvalue().encode("utf-8-sig")


def render_analysis_result(result: dict[str, Any]) -> None:
    sentiment = result["sentiment"]
    label, icon, tone, description = SENTIMENT_DISPLAY.get(
        sentiment,
        (sentiment.title(), "🔎", "neutral", "Analiz sonucu hazır."),
    )
    confidence = result["confidence"]
    st.markdown('<div class="section-heading">📊 &nbsp;Analiz sonucu</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="result-card {tone}">
            <div class="result-kicker">DUYGU DURUMU</div>
            <div class="result-main">
                <div class="result-icon">{icon}</div>
                <div>
                    <div class="result-label">{escape(label)}</div>
                    <div class="result-description">{escape(description)}</div>
                </div>
            </div>
            <div class="confidence-row"><span>Model güven skoru</span><strong>{confidence:.1%}</strong></div>
            <div class="confidence-track"><span class="confidence-fill" style="width: {confidence:.1%}"></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="scores-title">Genel duygu skorları</div>', unsafe_allow_html=True)
    score_columns = st.columns(len(result["scores"]))
    for column, (name, score) in zip(
        score_columns,
        sorted(result["scores"].items(), key=lambda item: item[1], reverse=True),
    ):
        score_tone = name if name in {"positive", "negative", "neutral"} else "neutral"
        with column:
            st.markdown(
                f"""
                <div class="score-card">
                    <div class="score-top"><span>{escape(name.title())}</span><strong>{score:.1%}</strong></div>
                    <div class="score-track"><span class="score-fill {score_tone}" style="width: {score:.1%}"></span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="scores-title">Konu bazlı duygu analizi</div>', unsafe_allow_html=True)
    st.caption(
        "Konu eşleşmesi sabit anahtar kelimelerle yapılır; her eşleşen cümle "
        "duygu modeliyle ayrı puanlanır."
    )
    if not result["aspects"]:
        st.info("Yorumda tanımlı konu başlıkları bulunamadı. Fiyat, kargo veya ürün kalitesi gibi bir ayrıntı ekleyebilirsin.")
        return
    aspect_columns = st.columns(2)
    for index, (name, detail) in enumerate(result["aspects"].items()):
        aspect_label, aspect_icon, aspect_tone, _ = SENTIMENT_DISPLAY.get(
            detail["sentiment"],
            (detail["sentiment"].title(), "🔎", "neutral", ""),
        )
        with aspect_columns[index % 2]:
            st.markdown(
                f"""
                <div class="score-card {aspect_tone}">
                    <div class="score-top"><span>{escape(name)}</span><strong>{escape(aspect_label)} {aspect_icon}</strong></div>
                    <div class="score-track"><span class="score-fill {aspect_tone}" style="width: {detail['confidence']:.1%}"></span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Eşleşen yorum bölümü")
            st.text(detail["snippet"])


def render_analytics(history: list[dict[str, Any]]) -> None:
    if not history:
        st.info("Analitik panelini doldurmak için önce birkaç yorum analiz et.")
        return

    counts = {sentiment: 0 for sentiment in SENTIMENT_DISPLAY}
    aspect_stats: dict[str, dict[str, int]] = {}
    for item in history:
        if item["sentiment"] in counts:
            counts[item["sentiment"]] += 1
        for name, detail in item["aspects"].items():
            stats = aspect_stats.setdefault(
                name,
                {"toplam": 0, "positive": 0, "neutral": 0, "negative": 0},
            )
            stats["toplam"] += 1
            if detail["sentiment"] in SENTIMENT_DISPLAY:
                stats[detail["sentiment"]] += 1

    average_confidence = sum(item["confidence"] for item in history) / len(history)
    metric_columns = st.columns(5)
    metrics = [
        ("Toplam analiz", str(len(history))),
        ("Ortalama güven", f"{average_confidence:.1%}"),
        ("Pozitif", str(counts["positive"])),
        ("Nötr", str(counts["neutral"])),
        ("Negatif", str(counts["negative"])),
    ]
    for column, (label, value) in zip(metric_columns, metrics):
        column.metric(label, value)

    chart_column, aspect_column = st.columns([1, 1.2])
    with chart_column:
        st.markdown("#### Duygu dağılımı")
        st.bar_chart(
            [
                {"Duygu": "Pozitif", "Analiz": counts["positive"]},
                {"Duygu": "Nötr", "Analiz": counts["neutral"]},
                {"Duygu": "Negatif", "Analiz": counts["negative"]},
            ],
            x="Duygu",
            y="Analiz",
            horizontal=True,
        )
    with aspect_column:
        st.markdown("#### En çok konuşulan konular")
        if aspect_stats:
            st.bar_chart(
                [
                    {"Konu": name, "Analiz": stats["toplam"]}
                    for name, stats in sorted(
                        aspect_stats.items(),
                        key=lambda item: item[1]["toplam"],
                        reverse=True,
                    )
                ],
                x="Konu",
                y="Analiz",
                horizontal=True,
            )
        else:
            st.caption("Henüz konu eşleşmesi bulunmuyor.")
    st.caption(
        "Analitikler yalnızca bu tarayıcı oturumunda yapılan analizleri kapsar. "
        "Konu bulma, tanımlı Türkçe/İngilizce anahtar kelimelere dayanır."
    )


def render_history(history: list[dict[str, Any]]) -> None:
    if not history:
        st.info("Bu oturumda henüz kayıtlı analiz yok.")
        return

    st.download_button(
        "⬇️ Geçmişi CSV olarak indir",
        data=history_csv(history),
        file_name="yorum-analiz-gecmisi.csv",
        mime="text/csv",
        use_container_width=True,
    )
    for item in history:
        label = SENTIMENT_DISPLAY.get(
            item["sentiment"],
            (item["sentiment"].title(), "🔎", "neutral", ""),
        )[0]
        with st.container(border=True):
            st.markdown(
                f"**{escape(label)}** · {item['confidence']:.1%} güven · "
                f"{escape(item['created_at'])}"
            )
            st.text(item["review"])
            if item["aspects"]:
                st.caption(
                    "Konu başlıkları: " + ", ".join(item["aspects"].keys())
                )


def main() -> None:
    st.set_page_config(
        page_title="Müşteri Yorum Analizi",
        page_icon="✨",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
        }
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 14% 0%, rgba(80, 73, 230, 0.2), transparent 34rem),
                radial-gradient(ellipse at 90% 18%, rgba(24, 197, 190, 0.11), transparent 30rem),
                #090d18;
        }
        [data-testid="stHeader"] {
            background: rgba(9, 13, 24, 0.72);
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1080px;
            padding: 3rem 2rem 2rem;
        }
        .stApp, .stApp p, .stApp label {
            color: #d7deec;
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        .hero {
            position: relative;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
            min-height: 270px;
            padding: 2.5rem 3rem;
            border: 1px solid rgba(164, 177, 255, 0.16);
            border-radius: 28px;
            background: linear-gradient(118deg, rgba(28, 36, 67, 0.97), rgba(17, 26, 42, 0.88));
            box-shadow: 0 28px 80px rgba(0, 0, 0, 0.26);
        }
        .hero:after {
            content: "";
            position: absolute;
            width: 300px;
            height: 300px;
            right: 7%;
            top: -165px;
            border-radius: 50%;
            background: rgba(91, 83, 255, 0.2);
            filter: blur(55px);
        }
        .hero-copy, .hero-art {
            position: relative;
            z-index: 1;
        }
        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.55rem;
            padding: 0.42rem 0.8rem;
            border: 1px solid rgba(135, 224, 218, 0.24);
            border-radius: 999px;
            background: rgba(36, 190, 178, 0.09);
            color: #9ce7de;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
        }
        .eyebrow-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #51e0c3;
            box-shadow: 0 0 12px #51e0c3;
        }
        .hero-title {
            margin: 1.25rem 0 0.65rem;
            color: #f7f8ff;
            font-size: clamp(2.2rem, 5vw, 3.65rem);
            font-weight: 760;
            letter-spacing: -0.055em;
            line-height: 1.08;
        }
        .hero-title span {
            background: linear-gradient(95deg, #a9a0ff, #65ddd0);
            background-clip: text;
            -webkit-background-clip: text;
            color: transparent;
        }
        .hero-subtitle {
            max-width: 540px;
            color: #aab5ca;
            font-size: 1.02rem;
            line-height: 1.7;
        }
        .hero-art {
            display: grid;
            place-items: center;
            flex: 0 0 190px;
            width: 190px;
            height: 190px;
            border: 1px solid rgba(178, 184, 255, 0.18);
            border-radius: 50%;
            background: radial-gradient(circle at 35% 30%, rgba(131, 117, 255, 0.29), rgba(22, 36, 56, 0.15) 70%);
            box-shadow: inset 0 0 40px rgba(133, 119, 255, 0.09), 0 0 60px rgba(90, 85, 235, 0.12);
        }
        .hero-orb {
            display: grid;
            place-items: center;
            width: 104px;
            height: 104px;
            border: 1px solid rgba(206, 211, 255, 0.38);
            border-radius: 50%;
            background: linear-gradient(145deg, #8275ff, #42cabe);
            box-shadow: 0 0 42px rgba(103, 134, 255, 0.45);
            color: white;
            font-size: 3.2rem;
        }
        .section-heading {
            margin: 2.3rem 0 1rem;
            color: #eef1fa;
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid rgba(162, 176, 205, 0.16);
            border-radius: 22px;
            background: rgba(17, 23, 37, 0.86);
            box-shadow: 0 18px 48px rgba(0, 0, 0, 0.15);
        }
        [data-testid="stTextArea"] label {
            color: #e6eaf4;
            font-weight: 650;
        }
        [data-testid="stTextArea"] textarea {
            min-height: 150px;
            border: 1px solid #303a50;
            border-radius: 14px;
            background: #0e1422;
            color: #eef1fa;
            line-height: 1.6;
        }
        [data-testid="stTextArea"] textarea:focus {
            border-color: #8275ff;
            box-shadow: 0 0 0 1px #8275ff, 0 0 24px rgba(130, 117, 255, 0.12);
        }
        [data-testid="stTextArea"] textarea::placeholder {
            color: #78859b;
        }
        .stButton > button[kind="primary"] {
            min-height: 3.1rem;
            border: 0;
            border-radius: 12px;
            background: linear-gradient(100deg, #7769f4, #38bfb5);
            color: #fff;
            font-size: 0.98rem;
            font-weight: 700;
            box-shadow: 0 8px 26px rgba(96, 104, 234, 0.23);
            transition: transform 160ms ease, box-shadow 160ms ease;
        }
        .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 30px rgba(96, 104, 234, 0.34);
            color: #fff;
        }
        .privacy-note {
            padding-top: 0.65rem;
            color: #8996ad;
            font-size: 0.82rem;
        }
        .result-card {
            padding: 1.45rem;
            border: 1px solid rgba(162, 176, 205, 0.18);
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(26, 34, 52, 0.95), rgba(15, 21, 34, 0.95));
        }
        .result-card.positive { border-color: rgba(67, 216, 171, 0.4); }
        .result-card.negative { border-color: rgba(255, 112, 132, 0.4); }
        .result-card.neutral { border-color: rgba(119, 172, 255, 0.4); }
        .result-kicker {
            color: #94a1b7;
            font-size: 0.72rem;
            font-weight: 750;
            letter-spacing: 0.13em;
        }
        .result-main {
            display: flex;
            align-items: center;
            gap: 1rem;
            margin: 1.15rem 0 1.3rem;
        }
        .result-icon {
            display: grid;
            place-items: center;
            width: 58px;
            height: 58px;
            border-radius: 17px;
            background: rgba(255, 255, 255, 0.07);
            font-size: 1.85rem;
        }
        .result-label {
            color: #f5f7fc;
            font-size: 1.8rem;
            font-weight: 750;
            letter-spacing: -0.04em;
        }
        .result-description {
            margin-top: 0.15rem;
            color: #a5b1c5;
            font-size: 0.91rem;
        }
        .confidence-row {
            display: flex;
            justify-content: space-between;
            margin-bottom: 0.55rem;
            color: #aeb9ca;
            font-size: 0.82rem;
        }
        .confidence-row strong { color: #f1f3fa; }
        .confidence-track, .score-track {
            height: 8px;
            overflow: hidden;
            border-radius: 999px;
            background: #283146;
        }
        .confidence-fill, .score-fill {
            display: block;
            height: 100%;
            border-radius: inherit;
        }
        .positive .confidence-fill, .score-fill.positive { background: linear-gradient(90deg, #35bd96, #6ce5b5); }
        .negative .confidence-fill, .score-fill.negative { background: linear-gradient(90deg, #e85f7c, #ff9a91); }
        .neutral .confidence-fill, .score-fill.neutral { background: linear-gradient(90deg, #648df5, #7ec9ff); }
        .scores-title {
            margin: 1.6rem 0 0.8rem;
            color: #dfe5f1;
            font-size: 0.95rem;
            font-weight: 700;
        }
        .score-card {
            padding: 1rem;
            border: 1px solid rgba(162, 176, 205, 0.14);
            border-radius: 16px;
            background: rgba(18, 24, 38, 0.82);
        }
        .score-top {
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.8rem;
            color: #b6c0d0;
            font-size: 0.83rem;
        }
        .score-top strong { color: #f1f3fa; }
        .score-card .score-track { height: 6px; }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            border-bottom: 1px solid rgba(162, 176, 205, 0.16);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            color: #9daac0;
        }
        .stTabs [aria-selected="true"] {
            color: #a9a0ff;
        }
        .footer-note {
            padding: 1.5rem 0 0.5rem;
            color: #748198;
            font-size: 0.78rem;
            text-align: center;
        }
        @media (max-width: 700px) {
            [data-testid="stMainBlockContainer"] { padding: 1.4rem 1rem 1rem; }
            .hero { min-height: auto; padding: 1.7rem; }
            .hero-art { display: none; }
            .hero-title { font-size: 2.45rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <section class="hero">
            <div class="hero-copy">
                <div class="eyebrow"><span class="eyebrow-dot"></span> Türkçe dahil · Çok dilli analiz</div>
                <div class="hero-title">Yorumların <span>duygusunu</span><br>anında keşfet.</div>
                <div class="hero-subtitle">Müşteri geri bildirimlerini saniyeler içinde analiz et. Her yorumun ardındaki hissi ve güven skorunu kolayca gör.</div>
            </div>
            <div class="hero-art"><div class="hero-orb">✦</div></div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    initialize_history()
    if "history_owner_id" not in st.session_state:
        st.session_state["history_owner_id"] = uuid.uuid4().hex
    owner_id = st.session_state["history_owner_id"]

    analyze_tab, analytics_tab, history_tab = st.tabs(
        ["✍️ Yeni analiz", "📊 Analitik", "🕘 Geçmiş"]
    )
    with analyze_tab:
        st.markdown('<div class="section-heading">Yorumunu analiz et</div>', unsafe_allow_html=True)
        with st.container(border=True):
            review = st.text_area(
                "Müşteri yorumun",
                placeholder="Örnek: Ürün çok kaliteli, fiyatı uygun ve kargo hızlıydı!",
                max_chars=5_000,
                height=150,
            )
            button_col, helper_col = st.columns([1, 1.35], vertical_alignment="center")
            with button_col:
                analyze = st.button(
                    "✦  Analizi başlat",
                    type="primary",
                    use_container_width=True,
                )
            with helper_col:
                st.markdown(
                    '<div class="privacy-note">🔒 Yorum ve sonuçlar bu oturumun geçmişine kaydedilir.</div>',
                    unsafe_allow_html=True,
                )

        if analyze:
            if not review.strip():
                st.warning("Lütfen analiz etmek için bir yorum girin.")
            else:
                with st.spinner("Yorum ve konu başlıkları analiz ediliyor..."):
                    result = analyze_review(load_classifier(), review.strip())
                    result["created_at"] = datetime.now(timezone.utc).astimezone().isoformat(
                        timespec="seconds"
                    )
                    save_history(owner_id, result)
                    st.session_state["latest_analysis"] = result
                st.success("Analiz tamamlandı ve oturum geçmişine kaydedildi.")

        latest_analysis = st.session_state.get("latest_analysis")
        if latest_analysis:
            render_analysis_result(latest_analysis)

    with analytics_tab:
        st.markdown('<div class="section-heading">Oturum analitiği</div>', unsafe_allow_html=True)
        render_analytics(load_history(owner_id))

    with history_tab:
        st.markdown('<div class="section-heading">Analiz geçmişin</div>', unsafe_allow_html=True)
        render_history(load_history(owner_id))
        st.caption(
            "SQLite geçmişi bu tarayıcı oturumuna özeldir. Streamlit Cloud yeniden "
            "başlatılır veya yeniden dağıtılırsa yerel veritabanı sıfırlanabilir."
        )

    st.markdown(
        '<div class="footer-note">Yapay zeka destekli duygu analizi · Türkçe ve çok dilli yorum desteği</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
