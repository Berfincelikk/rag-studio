import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_studio.core import Chunk, answer, chunk_text, ingest, load_index, retrieve, save_index, tokens


class CoreTests(unittest.TestCase):
    def test_chunk_overlap(self):
        self.assertEqual(chunk_text("a b c d e", 3, 1), ["a b c", "c d e"])
        self.assertEqual(chunk_text("", 3, 1), [])
        with self.assertRaises(ValueError):
            chunk_text("abc", 2, 2)

    def test_turkish_tokens(self):
        self.assertEqual(tokens("İSTANBUL ışık"), ["istanbul", "isik"])

    def test_ranking_and_no_match(self):
        chunks = [Chunk("a", 1, 0, "Atlas weekly review Thursday"),
                  Chunk("b", 1, 0, "Orbit monthly release dashboard")]
        self.assertEqual(retrieve(chunks, "Thursday")[0][1].source, "a")
        self.assertEqual(answer(chunks, "zebra")["status"], "no_match")
        with self.assertRaises(ValueError):
            retrieve(chunks, "Atlas", 0)

    def test_index_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            doc = Path(directory) / "notes.md"
            doc.write_text("Merhaba dünya", encoding="utf-8")
            chunks = ingest([doc])
            index = Path(directory) / "index.json"
            save_index(chunks, index)
            self.assertEqual(load_index(index), chunks)
            self.assertEqual(answer(chunks, "dünya")["evidence"][0]["page"], 1)


if __name__ == "__main__":
    unittest.main()
