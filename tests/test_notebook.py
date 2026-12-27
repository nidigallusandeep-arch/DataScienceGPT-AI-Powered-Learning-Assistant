"""Execute the notebook's real cells with an offline stream fixture."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import assistant

class NotebookTests(unittest.TestCase):
    def test_notebook(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] / "DataScienceGPT.ipynb").read_text())
        self.assertEqual(notebook["nbformat"], 4)
        cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        namespace = {}
        for cell in cells[1:]:
            compile(cell, "notebook-cell", "exec")
        exec(cells[1], namespace)
        with patch("assistant.get_config", return_value=("fixture", "fixture-model")):
            namespace["get_config"] = assistant.get_config
            exec(cells[2], namespace)
        exec(cells[3], namespace)
        calls, outputs = [], []
        def fake_stream(question, sources, *args):
            calls.append(question)
            yield "Notebook fixture "
            yield "[S1]." if sources else "general."
        def fake_display(markdown, display_id=False):
            outputs.append(markdown.data)
            return SimpleNamespace(update=lambda md: outputs.append(md.data))
        namespace["stream_answer"] = fake_stream
        namespace["display"] = fake_display
        self.assertIn("Notebook fixture", namespace["ask"]("What is Python?"))
        self.assertIn("General AI explanation", namespace["ask"]("What is photosynthesis?"))
        self.assertEqual(calls, ["What is Python?", "What is photosynthesis?"])
        self.assertTrue(any("▌" in text for text in outputs))

if __name__=="__main__":
    unittest.main()
