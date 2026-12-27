"""Native Streamlit smoke tests, with provider confined to a test fixture."""
import unittest
from unittest.mock import patch
from pathlib import Path
from streamlit.testing.v1 import AppTest

class UITests(unittest.TestCase):
    def test_app(self):
        calls = []
        def stream(question, sources, *args, **kwargs):
            calls.append((question, sources))
            yield "Fixture response "
            yield "[S1]." if sources else "without source."
        with patch("assistant.stream_answer", stream):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "native_app.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            app.chat_input[0].set_value("What is F_score?").run()
            self.assertFalse(app.exception)
            self.assertEqual(calls[-1][0], "What is F_score?")
            self.assertEqual(calls[-1][1][0]["heading"], "73. F1 score")
            self.assertEqual(len(app.session_state["messages"]), 2)
            app.chat_input[0].set_value("What is photosynthesis?").run()
            self.assertFalse(app.exception)
            self.assertEqual(calls[-1][0], "What is photosynthesis?")
            self.assertFalse(calls[-1][1])
            self.assertEqual(len(calls), 2)
            self.assertIn("General AI explanation", app.session_state["messages"][-1]["content"])
            [b for b in app.button if "New chat" in b.label][0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["messages"], [])

    def test_retry(self):
        calls = []
        def stream(question, sources, *args, **kwargs):
            calls.append(question)
            if len(calls) == 1:
                raise RuntimeError("provider exception")
            yield "Fixture successful response [S1]."
        with patch("assistant.stream_answer", stream):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "native_app.py"), default_timeout=30).run()
            app.chat_input[0].set_value("What is Python?").run()
            self.assertTrue(app.session_state["messages"][-1]["error"])
            [b for b in app.button if "Retry last answer" in b.label][0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(calls, ["What is Python?", "What is Python?"])
            self.assertEqual(len(app.session_state["messages"]), 2)
            self.assertFalse(app.session_state["messages"][-1]["error"])

if __name__ == "__main__":
    unittest.main()
