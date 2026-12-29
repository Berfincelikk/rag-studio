import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_studio.core import Chunk
from rag_studio.search import reciprocal_rank_fusion, search

A = Chunk("a.md", 1, 0, "Alpha")
B = Chunk("b.md", 2, 0, "Beta")
C = Chunk("c.md", 1, 1, "Gamma")


class SearchTests(unittest.TestCase):
    def test_fusion_different_rankings_and_duplicates(self):
        hits = reciprocal_rank_fusion({"tfidf": [(0.9, A), (0.8, B), (0.7, A)],
                                       "semantic": [(0.9, B), (0.8, C), (0.7, A)]}, 3)
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0].chunk, B)
        self.assertEqual(hits[0].method_ranks, {"tfidf": 2, "semantic": 1})
        self.assertAlmostEqual(hits[0].score, 1 / 62 + 1 / 61)
        self.assertEqual(hits[1].method_scores["tfidf"], 0.9)

    def test_hybrid_uses_both_retrievers_and_threshold(self):
        with patch("rag_studio.search.retrieve", return_value=[(0.8, A)]), \
             patch("rag_studio.search.semantic_retrieve", return_value=[(0.7, B), (0.2, C)]):
            hits = search([A, B, C], "q", 2, "hybrid", min_similarity=0.5)
        self.assertEqual({h.chunk.source for h in hits}, {"a.md", "b.md"})

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({}, constant=0)
        with self.assertRaises(ValueError):
            search([], "q", k=4, candidate_k=2)
