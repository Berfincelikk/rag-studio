import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_studio.core import Chunk
from rag_studio.search import Hit
from rag_studio.validation import insufficient_answer, validate_answer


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

    def test_citation_only_and_non_content_answers_are_rejected(self):
        for text in ("[1].", "[1]", "[1] [1]", "  [1]  \n",
                     "   ", "", "!!!", "✨ @#$ [1].", "\u200b\t[1]"):
            with self.subTest(text=text):
                result = validate_answer(text, self.hits)
                self.assertEqual(result["status"], "empty_answer")
                self.assertIsNone(result["answer"])
                self.assertEqual(result["claims"], [])
                self.assertEqual(result["faithfulness_status"], "not_evaluated")

    def test_reference_validity_does_not_establish_faithfulness(self):
        # The source says Thursday. Reference checking cannot establish entailment.
        result = validate_answer("Review is Friday [1].", self.hits)
        self.assertEqual(result["status"], "valid_references")
        self.assertEqual(result["faithfulness_status"], "not_evaluated")
        self.assertEqual(result["claims"][0]["citation_ids"], [1])
        self.assertEqual(result["sources"][0]["text"], "Review is Thursday.")

    def test_unicode_and_numeric_answers_remain_valid(self):
        for text in ("İnceleme perşembe [1].", "42 [1]."):
            with self.subTest(text=text):
                self.assertEqual(validate_answer(text, self.hits)["status"], "valid_references")

    def test_missing_reference_in_one_sentence(self):
        result = validate_answer("Review is Thursday [1]. Another claim.", self.hits)
        self.assertEqual(result["status"], "missing_citations")
        self.assertIsNone(result["answer"])

    def test_status_precedence_and_empty_helper(self):
        self.assertEqual(validate_answer("[9].", self.hits)["status"], "invalid_citations")
        self.assertEqual(validate_answer("[9].", [])["status"], "insufficient_evidence")
        self.assertEqual(insufficient_answer()["faithfulness_status"], "not_evaluated")
