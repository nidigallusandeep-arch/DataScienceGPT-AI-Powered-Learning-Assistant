"""Regression tests for uploaded backend. No live AI, web or generated-code execution."""
import json
import importlib.util
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from assistant import (
    adaptive_retrieve, curated_example, fit_sources, build_messages,
    IncompleteGenerationError, stream_answer, load_roadmap,
)
from quality import answer_issues, check_python_blocks
from web_search import search_web, documentation_domains
from workspace import Workspace


class StaticRegressionTests(unittest.TestCase):
    def test_recent_hallucinations_detected(self):
        result = answer_issues("""```python
from langgraph.prebuilt import create_retrieval_chain
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
bm25 = BM25Retriever.from_documents([])
bm25.save_local("bm25_index")
BM25Retriever.load_local("bm25_index")
bm25.get_relevant_documents("query", k=5)
chat = ChatGroq(model="example")
chat.invoke({"input": "prompt"})
```""")
        for issue in ("create_retrieval_chain", "save_local/load_local", "invoke(query)", "bare input dictionary"):
            self.assertTrue(any(issue in w for w in result), result)

    def test_safe_syntax_diagnostic(self):
        self.assertFalse(answer_issues('```python\nraise RuntimeError("must not execute")\n```'))
        self.assertTrue(answer_issues('```python\nprint(undefined_test_variable)\n```'))
        self.assertTrue(check_python_blocks('```python\nprint(1)')[1])

    def test_curated_exact_source_and_request_match(self):
        q = "Design a hybrid Agentic RAG with LangGraph, FAISS and runnable Python code."
        row = curated_example(q)
        self.assertEqual(row["text"], Path("examples/agentic_hybrid.py").read_text())
        rows = fit_sources([row])
        self.assertEqual(rows[0]["text"], row["text"])
        self.assertIn("not a new implementation", build_messages(q, rows)[0]["content"])
        self.assertIsNone(curated_example("Design agentic RAG with LangGraph and Pinecone code."))
        self.assertIsNone(curated_example("Explain LangGraph"))

    def test_retrieval_actual_roadmap(self):
        kb = load_roadmap()
        self.assertEqual(kb.documents, 141)
        self.assertEqual(adaptive_retrieve(kb, "what is F_score?")[0]["heading"], "73. F1 score")
        self.assertEqual(adaptive_retrieve(kb, "what is Python?")[0]["heading"], "1. Python")
        self.assertEqual(adaptive_retrieve(kb, "What is photosynthesis?"), [])
        rows = adaptive_retrieve(kb, "Explain cross-encoder reranking and query decomposition and contextual compression with examples", 5)
        self.assertTrue(rows)
        self.assertEqual(len({(r["source"], r["heading"], r["text"]) for r in rows}), len(rows))

    def test_documentation_opt_in_payload(self):
        self.assertEqual(documentation_domains("What is photosynthesis?"), [])
        seen = []
        def handler(req):
            seen.append(json.loads(req.content))
            return httpx.Response(200, json={"results": [
                {"url":"https://docs.langchain.com/example", "content":"Reference", "title":"Documentation"},
                {"url":"javascript:alert(1)", "content":"Not allowed"}]})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            rows = search_web("Correct LangGraph and Groq API code", "fixture", client=client)
        self.assertEqual(seen[0]["include_domains"], [
            "docs.langchain.com", "reference.langchain.com", "console.groq.com"])
        self.assertEqual(len(rows), 1)


class StreamingRegressionTests(unittest.TestCase):
    class FakeRateLimit(Exception):
        def __init__(self, seconds, body="per minute"):
            self.status_code = 429
            self.response = SimpleNamespace(headers={"retry-after": str(seconds)})
            self.body = body

    @staticmethod
    def make_client(create):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def test_short_retry_only_before_visible_delta(self):
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise self.FakeRateLimit(1)
            class Stream:
                def __iter__(self):
                    yield SimpleNamespace(choices=[SimpleNamespace(
                        delta=SimpleNamespace(content="Answer"), finish_reason="stop")])
                def close(self): pass
            return Stream()
        with patch("assistant.time.sleep") as pause:
            answer = "".join(stream_answer("Question", [], "fixture", client=self.make_client(create)))
        self.assertEqual(answer, "Answer")
        self.assertEqual(len(calls), 2)
        pause.assert_called_once_with(1)

    def test_daily_and_long_wait_not_retried(self):
        for exc in (self.FakeRateLimit(1, "tokens per day"), self.FakeRateLimit(18)):
            calls = []
            def create(**kwargs):
                calls.append(kwargs)
                raise exc
            with self.assertRaises(self.FakeRateLimit):
                list(stream_answer("Question", [], "fixture", client=self.make_client(create)))
            self.assertEqual(len(calls), 1)

    def test_no_restart_after_partial_text(self):
        calls = []
        outer = self
        class Stream:
            def __iter__(self):
                yield SimpleNamespace(choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="Partial "), finish_reason=None)])
                raise outer.FakeRateLimit(1)
            def close(self): pass
        def create(**kwargs):
            calls.append(kwargs)
            return Stream()
        with self.assertRaises(self.FakeRateLimit):
            list(stream_answer("Question", [], "fixture", client=self.make_client(create)))
        self.assertEqual(len(calls), 1)


class WorkspaceUpgradeTests(unittest.TestCase):
    def run_chat(self, question, generator, reviewer=None, **options):
        w = Workspace(generator=generator, reviewer=reviewer)
        def req(path, method="GET", body=None):
            r = w.dispatch({"id":uuid.uuid4().hex, "path":path, "method":method,
                            "body":body}, "fixture-only")
            self.assertEqual(r["status"], 200, r)
            return r["body"]
        cid = req("/api/chats", "POST")["id"]
        mid = req(f"/api/chats/{cid}/generate", "POST", {"question":question, **options})["id"]
        for _ in range(500):
            message = req(f"/api/chats/{cid}/progress/{mid}")
            if message["status"] != "generating":
                return message
            time.sleep(.01)
        self.fail("Timed out")

    def test_reference_is_actual_code_not_model_invention(self):
        q = "Build a multi-agent LangGraph RAG with hybrid search and runnable Python code."
        calls = []
        def generate(q, rows, *args):
            calls.append(rows)
            yield "The graph retrieves and validates evidence."
            yield "\n```python\nfrom langgraph.prebuilt import create_retrieval_chain\n```"
        m = self.run_chat(q, generate)
        actual = Path("examples/agentic_hybrid.py").read_text().rstrip()
        self.assertIn(actual, m["content"])
        self.assertNotIn("create_retrieval_chain", m["content"])
        self.assertIn("The graph retrieves and validates evidence", m["content"])
        self.assertEqual(m["sources"][0]["kind"], "example")
        self.assertEqual(m["status"], "done")
        self.assertEqual(len(calls), 1)

    def test_truncated_answer_recovers_once(self):
        calls = []
        def generate(*args):
            yield "```python\ndef incomplete("
            raise IncompleteGenerationError("Token limit")
        def review(*args):
            calls.append(args[-1])
            yield "```python\nprint('complete')\n```"
        m = self.run_chat("Give runnable Python code for a basic loop", generate, review)
        self.assertEqual(m["status"], "done")
        self.assertEqual(len(calls), 1)
        self.assertIn("print('complete')", m["content"])
        self.assertNotIn("def incomplete", m["content"])
        self.assertIn("Incomplete answer replaced", m["notice"])

    def test_second_truncation_remains_error(self):
        def generate(*args):
            yield "Partial answer"
            raise IncompleteGenerationError("Token limit")
        def review(*args):
            yield "Still partial"
            raise IncompleteGenerationError("Second limit")
        m = self.run_chat("Explain Python", generate, review)
        self.assertEqual(m["status"], "error")
        self.assertIn("Partial answer", m["content"])
        self.assertNotIn("Still partial", m["content"])
        self.assertIn("Token limit", m["error"])

    def test_known_api_error_repairs_live_code(self):
        calls = []
        def generate(*args):
            yield "```python\nfrom langgraph.prebuilt import create_retrieval_chain\n```"
        def review(*args):
            calls.append(args[-1])
            yield "```python\nfrom langgraph.graph import StateGraph\n```"
        m = self.run_chat("Give Python code for LangGraph graph setup", generate, review)
        self.assertEqual(m["status"], "done")
        self.assertEqual(len(calls), 1)
        self.assertIn("StateGraph", m["content"])
        self.assertNotIn("create_retrieval_chain", m["content"])

@unittest.skipUnless(importlib.util.find_spec("langgraph"), "requires installed LangGraph")
class OptionalGraphRegressionTests(unittest.TestCase):
    def test_provider_failure_stops_graph(self):
        from examples.agentic_hybrid import build_agent
        calls = []
        def generate(*args):
            calls.append(args)
            raise RuntimeError("provider detail")
        graph = build_agent(lambda q,k: [{"text":"evidence","id":"S1"}],
                            generate, lambda *a: True)
        state = graph.invoke({"question": "Test", "attempts": 0})
        self.assertEqual(len(calls), 1)
        self.assertEqual(state["answer"], "")
        self.assertTrue(state["error"])
        self.assertFalse(state["supported"])

    def test_rewrite_provider_failure_stops_graph(self):
        from examples.agentic_hybrid import build_agent
        calls = []
        def generate(*args):
            calls.append(args)
            return "General"
        def rewrite(*args):
            raise RuntimeError("provider detail")
        graph = build_agent(lambda q,k: [], generate, lambda *a: False, rewrite)
        state = graph.invoke({"question": "Test", "attempts": 0})
        self.assertEqual(calls, [])
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["answer"], "")
        self.assertTrue(state["error"])


if __name__ == "__main__":
    unittest.main()
