import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_studio.ui_helpers import ingest_uploads, run_query


class UIHelperTests(unittest.TestCase):
    def test_upload_and_query(self):
        chunks = ingest_uploads([("notes.txt", b"Atlas review is Thursday.")])
        result = run_query(chunks, "Atlas Thursday", k=1)
        self.assertEqual(result["hits"][0]["source"], "notes.txt")
        self.assertGreaterEqual(result["retrieval_ms"], 0)

    def test_insufficient_and_duplicate_upload(self):
        chunks = ingest_uploads([("notes.md", b"Atlas")])
        self.assertTrue(run_query(chunks, "zebra", k=1)["insufficient"])
        with self.assertRaises(ValueError):
            ingest_uploads([("a.txt", b"one"), ("a.txt", b"two")])

    def test_ollama_unavailable_keeps_passages(self):
        from unittest.mock import patch
        chunks = ingest_uploads([("notes.txt", b"Atlas review Thursday")])
        with patch("rag_studio.ui_helpers.generate", side_effect=OSError("offline")):
            result = run_query(chunks, "Atlas", k=1, model="local")
        self.assertEqual(result["answer"]["status"], "generation_unavailable")
        self.assertEqual(result["hits"][0]["source"], "notes.txt")

    def test_empty_generated_answer_warns(self):
        from unittest.mock import patch
        chunks = ingest_uploads([("notes.txt", b"Atlas review Thursday")])
        with patch("rag_studio.ui_helpers.generate", return_value="[1]."):
            result = run_query(chunks, "Atlas", k=1, model="local")
        self.assertEqual(result["answer"]["status"], "empty_answer")
        self.assertTrue(result["insufficient"])
        self.assertEqual(len(result["hits"]), 1)
