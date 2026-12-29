import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit not installed")
class StreamlitAppTests(unittest.TestCase):
    def make_indexed_app(self):
        from streamlit.testing.v1 import AppTest
        from rag_studio.core import Chunk
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.session_state["chunks"] = [Chunk("notes.txt", 1, 0, "Atlas review is Thursday.")]
        app.run(timeout=20)
        app.text_input[0].set_value("When is Atlas review?")
        next(button for button in app.button if button.label == "Search").click().run(timeout=20)
        self.assertEqual(len(app.exception), 0)
        self.assertIn("result", app.session_state)
        return app

    def test_app_starts(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "RAG Studio")

    def test_settings_change_clears_result_without_search(self):
        for widget, value in [("method", "hybrid"), ("top_k", 1), ("rerank", True),
                              ("candidates", 10), ("constant", 30),
                              ("threshold", 0.4), ("generate", True)]:
            with self.subTest(widget=widget):
                app = self.make_indexed_app()
                if widget == "method":
                    app.selectbox[0].set_value(value)
                elif widget in {"rerank", "generate"}:
                    label = "Enable reranking" if widget == "rerank" else "Generate with Ollama"
                    next(box for box in app.checkbox if box.label == label).set_value(value)
                elif widget == "threshold":
                    app.slider[0].set_value(value)
                else:
                    label = {"top_k": "Top-k", "candidates": "Candidates", "constant": "RRF constant"}[widget]
                    next(number for number in app.number_input if number.label == label).set_value(value)
                app.run(timeout=20)
                self.assertEqual(len(app.exception), 0)
                self.assertNotIn("result", app.session_state)
                self.assertNotIn("result_settings", app.session_state)

    def test_unchanged_settings_keep_result_and_new_search_works(self):
        app = self.make_indexed_app()
        original = app.session_state["result"]
        app.text_input[0].set_value("Atlas Thursday")
        app.run(timeout=20)
        self.assertEqual(app.session_state["result"], original)
        next(button for button in app.button if button.label == "Search").click().run(timeout=20)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["result"]["hits"][0]["source"], "notes.txt")
