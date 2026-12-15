import tempfile
import unittest
from pathlib import Path

from frontend.app import (
    analyze_review,
    extract_aspect_snippets,
    history_csv,
    initialize_history,
    load_history,
    normalize_prediction_groups,
    save_history,
)


class AnalysisTests(unittest.TestCase):
    def test_extracts_aspects_from_matching_sentences(self) -> None:
        snippets = extract_aspect_snippets(
            "Ürün çok kaliteli. Kargo geç geldi. Fiyatı da pahalı."
        )

        self.assertEqual(snippets["Ürün ve kalite"], "Ürün çok kaliteli.")
        self.assertEqual(snippets["Teslimat ve kargo"], "Kargo geç geldi.")
        self.assertEqual(snippets["Fiyat ve değer"], "Fiyatı da pahalı.")
        self.assertNotIn("Müşteri hizmetleri", snippets)

    def test_normalizes_single_and_batched_pipeline_outputs(self) -> None:
        rows = [{"label": "positive", "score": 0.9}]

        self.assertEqual(normalize_prediction_groups(rows), [rows])
        self.assertEqual(normalize_prediction_groups([rows, rows]), [rows, rows])

    def test_analyzes_overall_sentiment_and_matching_aspects(self) -> None:
        class FakeClassifier:
            def __call__(self, texts: list[str]) -> list[list[dict[str, object]]]:
                results = []
                for index, text in enumerate(texts):
                    if index == 0:
                        sentiment = "positive"
                    elif "geç" in text or "pahalı" in text:
                        sentiment = "negative"
                    else:
                        sentiment = "positive"
                    results.append(
                        [
                            {"label": sentiment, "score": 0.9},
                            {"label": "neutral", "score": 0.08},
                            {
                                "label": "positive" if sentiment == "negative" else "negative",
                                "score": 0.02,
                            },
                        ]
                    )
                return results

        result = analyze_review(
            FakeClassifier(),
            "Ürün çok kaliteli. Kargo geç geldi. Fiyatı da pahalı.",
        )

        self.assertEqual(result["sentiment"], "positive")
        self.assertEqual(result["aspects"]["Teslimat ve kargo"]["sentiment"], "negative")
        self.assertEqual(result["aspects"]["Fiyat ve değer"]["sentiment"], "negative")


class HistoryTests(unittest.TestCase):
    def test_sqlite_history_is_scoped_to_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "history.sqlite3"
            initialize_history(db_path)
            result = {
                "created_at": "2026-01-01T12:00:00+00:00",
                "text": "Teslimat çok hızlıydı.",
                "sentiment": "positive",
                "confidence": 0.95,
                "scores": {"positive": 0.95, "neutral": 0.03, "negative": 0.02},
                "aspects": {},
            }

            save_history("owner-a", result, db_path)
            save_history("owner-b", result, db_path)

            self.assertEqual(len(load_history("owner-a", db_path)), 1)
            self.assertEqual(len(load_history("owner-b", db_path)), 1)
            self.assertEqual(load_history("owner-a", db_path)[0]["review"], result["text"])

    def test_csv_export_escapes_spreadsheet_formulas(self) -> None:
        result = {
            "created_at": "2026-01-01T12:00:00+00:00",
            "review": "  =HYPERLINK(\"https://example.com\")",
            "sentiment": "neutral",
            "confidence": 0.7,
            "aspects": {},
        }

        exported = history_csv([result]).decode("utf-8-sig")

        self.assertIn("'  =HYPERLINK", exported)


if __name__ == "__main__":
    unittest.main()
