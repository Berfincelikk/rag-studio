import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_studio.core import Chunk
from rag_studio.search import Hit
from rag_studio.reranking import CrossEncoderReranker, rerank


class FakeRanker:
    def score(self, question, passages):
        return [float(i) for i in range(len(passages))]


class RerankTests(unittest.TestCase):
    def test_order_and_metadata(self):
        a = Hit(Chunk("a", 2, 3, "first"), 0.8, {"tfidf": 0.8})
        b = Hit(Chunk("b", 4, 5, "second"), 0.4, {"tfidf": 0.4})
        hits = rerank("q", [a, b], FakeRanker(), 1)
        self.assertEqual(hits[0].chunk, b.chunk)
        self.assertEqual(hits[0].method_scores, b.method_scores)
        self.assertEqual(hits[0].rerank_score, 1.0)
        self.assertIsNone(b.rerank_score)

    def test_missing_dependency(self):
        with patch.dict(sys.modules, {"sentence_transformers": None}):
            with self.assertRaisesRegex(RuntimeError, "Install reranking"):
                CrossEncoderReranker().score("q", ["text"])

    def test_wrong_score_count(self):
        class BadRanker:
            def score(self, question, passages):
                return []
        with self.assertRaises(ValueError):
            rerank("q", [Hit(Chunk("a", 1, 0, "text"), 1)], BadRanker(), 1)
