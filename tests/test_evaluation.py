import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_studio.evaluation import evaluate, load_dataset, metrics, report


class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        a, b, c = ("a", 1, 0), ("b", 1, 0), ("c", 1, 0)
        result = metrics([c, a, a, b], {a, b}, 3)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["mrr"], 0.5)
        self.assertEqual(metrics([], {a}, 2)["mrr"], 0)

    def test_dataset_and_tfidf(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "evaluation.json"
        chunks, cases = load_dataset(path)
        result = evaluate(chunks, cases, methods=("tfidf",), k=1)
        self.assertIn("baseline", result["tfidf"])
        self.assertIn("Precision@K", report(result, 1, 20, 60))
        self.assertIn("Timings may include model loading and preparation", report(result, 1, 20, 60))

    def test_semantic_unavailable(self):
        with patch("rag_studio.evaluation.search", side_effect=ImportError("missing")):
            result = evaluate([], [{"question": "q", "relevant": [{"source": "a", "page": 1, "chunk": 0}]}],
                              methods=("semantic",))
        self.assertIn("unavailable", result["semantic"])
