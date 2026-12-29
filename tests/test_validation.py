import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_studio.core import Chunk
from rag_studio.search import Hit
from rag_studio.validation import validate_answer


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.hits = [Hit(Chunk("notes.md", 2, 3, "Review is Thursday."), 0.8)]

    def test_valid_reference_trace(self):
        result = validate_answer("Review is Thursday [1].", self.hits)
        self.assertEqual(result["status"], "valid_references")
        self.assertEqual(result["claims"][0]["citation_ids"], [1])
        self.assertEqual(result["sources"][0]["chunk"], 3)

    def test_invalid_missing_and_insufficient(self):
        self.assertEqual(validate_answer("Friday [2].", self.hits)["status"], "invalid_citations")
        self.assertEqual(validate_answer("Friday.", self.hits)["status"], "missing_citations")
        self.assertEqual(validate_answer("Friday [1].", [])["status"], "insufficient_evidence")
        self.assertIsNone(validate_answer("Friday.", self.hits)["answer"])
