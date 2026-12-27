"""Offline integration tests: real dataset and SDK; no paid/live requests."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import Groq
from assistant import (
    build_messages, cited_sources, finish_answer, load_roadmap, load_uploads,
    stream_answer, safe_error, GenerationError, GENERAL_LABELS,
)


class AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_roadmap()

    def test_roadmap(self):
        self.assertEqual(self.kb.documents, 141)
        self.assertEqual(len(self.kb.chunks), 1256)

    def test_retrieval(self):
        for question, heading in [
            ("What is Python?", "1. Python"), ("What is Pyhon?", "1. Python"),
            ("What is F_score?", "73. F1 score"),
            ("What is a confusion matrix?", "64. Confusion matrix"),
            ("What is RAG?", "1. RAG"),
        ]:
            with self.subTest(question=question):
                self.assertEqual(self.kb.retrieve(question)[0]["heading"], heading)

    def test_python_ai(self):
        rows = self.kb.retrieve("Why Python is used for Machine Learning and Generative AI?")
        self.assertTrue(rows)
        self.assertTrue(all("roadmap_additions" in r["source"] for r in rows))

    def test_general_question(self):
        self.assertEqual(self.kb.retrieve("What is photosynthesis?"), [])
        payload = json.loads(build_messages("What is photosynthesis?", [])[1]["content"])
        self.assertEqual(payload["references"], [])
        self.assertEqual(payload["question"], "What is photosynthesis?")
        text, cited = finish_answer("A general answer.", [])
        self.assertIn(GENERAL_LABELS["English"], text)
        self.assertEqual(cited, [])

    def test_current_question_only(self):
        for question in ["What is confusion matrix?", "What is Python?"]:
            messages = build_messages(question, self.kb.retrieve(question))
            self.assertEqual(len(messages), 2)
            self.assertEqual(json.loads(messages[1]["content"])["question"], question)
        self.assertNotIn("What is confusion matrix?", messages[1]["content"])

    def test_language(self):
        messages = build_messages("What is Python?", [], language="Telugu")
        self.assertIn("Answer primarily in Telugu", messages[0]["content"])
        text, _ = finish_answer("Python", [], "Telugu")
        self.assertIn(GENERAL_LABELS["Telugu"], text)

    def test_citations(self):
        rows = self.kb.retrieve("What is Python?")
        text, used = finish_answer("Python example [S1, S99].\n```python\nprint('[S2]')\n```", rows)
        self.assertNotIn("S99", text)
        self.assertEqual(used, rows[:1])
        self.assertIn("print('[S2]')", text)
        self.assertEqual(cited_sources("No citation", rows), [])

    def test_upload_isolation(self):
        custom = load_uploads([("garden.md", b"# Gardening\nWater the seedlings gently.")])
        self.assertEqual(custom.retrieve("What is Python?"), [])
        self.assertTrue(custom.retrieve("Gardening"))
        self.assertTrue(self.kb.retrieve("What is Python?"))

    def test_missing_key(self):
        with self.assertRaises(GenerationError):
            list(stream_answer("Explain Python", [], "", "model"))

    def sdk_client(self, handler):
        # Groq's real HTTP streaming decoder runs over an in-memory transport.
        http = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
        return Groq(api_key="fixture-only", http_client=http, max_retries=0)

    def test_sdk_stream(self):
        calls = []
        def handler(request):
            data = json.loads(request.content)
            calls.append(data)
            self.assertTrue(data["stream"])
            self.assertEqual(data["model"], "openai/gpt-oss-20b")
            self.assertEqual(data["reasoning_effort"], "low")
            self.assertEqual(data["max_completion_tokens"], 1200)
            self.assertEqual(json.loads(data["messages"][1]["content"])["question"], "What is Python?")
            def event(delta, reason=None):
                return "data: " + json.dumps({
                    "id":"fixture", "object":"chat.completion.chunk", "created":1,
                    "model":"openai/gpt-oss-20b",
                    "choices":[{"index":0,"delta":delta,"finish_reason":reason}]
                }) + "\n\n"
            body = event({"reasoning":"not user-facing"}) + event({"content":"First "}) + event({"content":"second [S1]."}) + event({}, "stop") + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type":"text/event-stream"}, content=body)
        with self.sdk_client(handler) as provider:
            generated = list(stream_answer("What is Python?", self.kb.retrieve("What is Python?"),
                                           "fixture-only", client=provider))
        self.assertEqual(generated, ["First ", "second [S1]."])
        self.assertEqual(len(calls), 1)

    def test_sdk_rate_limit(self):
        def handler(request):
            return httpx.Response(429, headers={"retry-after":"18"},
                                  json={"error":{"message":"rate limit","type":"rate_limit"}})
        with self.sdk_client(handler) as provider:
            with self.assertRaises(Exception) as error:
                list(stream_answer("Question", [], "fixture-only", client=provider))
        self.assertIn("18 seconds", safe_error(error.exception))

    def test_empty_stream(self):
        class Empty:
            def __iter__(self): return iter([])
            def close(self): pass
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: Empty())))
        with self.assertRaises(GenerationError):
            list(stream_answer("Question", [], "fixture-only", client=client))

    def test_limited_stream(self):
        class Limited:
            def __iter__(self):
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="partial"), finish_reason="length")])
            def close(self): pass
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: Limited())))
        stream = stream_answer("Question", [], "fixture-only", client=client)
        self.assertEqual(next(stream), "partial")
        with self.assertRaises(GenerationError):
            next(stream)


if __name__ == "__main__":
    unittest.main()
