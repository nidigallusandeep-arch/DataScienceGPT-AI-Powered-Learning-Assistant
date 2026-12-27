import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from assistant import load_roadmap, build_messages, stream_answer
from quality import check_python_blocks, code_notice, reciprocal_rank_fusion, retrieval_metrics
from rag_core import Chunk, build_keyword_index, build_index, hybrid_retrieve
from workspace import Workspace
import test_workspace


class AdvancedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_roadmap()

    def test_rrf_by_id(self):
        self.assertEqual(reciprocal_rank_fusion(["a", "b"], ["c", "b"]), ["b", "a", "c"])
        self.assertEqual(reciprocal_rank_fusion(["a", "a", "b"], ["b"]), ["b", "a"])

    def test_metrics(self):
        metrics = retrieval_metrics(["A", "B", "D"], {"A", "C"}, 3)
        self.assertAlmostEqual(metrics["precision_at_k"], 1/3)
        self.assertEqual(metrics["recall_at_k"], .5)
        self.assertEqual(metrics["reciprocal_rank_at_k"], 1)
        self.assertEqual(retrieval_metrics(["B", "C", "A"], {"A"}, 3)["reciprocal_rank_at_k"], 1/3)

    def test_safe_syntax(self):
        # Parsing dangerous-looking text must not execute it.
        self.assertEqual(check_python_blocks('```python\nraise RuntimeError("Never execute")\n```'), (1, []))
        self.assertTrue(check_python_blocks('```python\nif True print(1)\n```')[1])
        self.assertTrue(check_python_blocks('```python\nprint("hi")')[1])
        self.assertIn("not been tested", code_notice('```python\nprint(1)\n```'))
        self.assertEqual(code_notice('```sql\nSELECT 1;\n```'), "")

    def test_advanced_retrieval(self):
        query = "Explain hybrid search, metadata filtering, query decomposition, cross-encoder reranking and contextual compression."
        rows = self.kb.retrieve(query)
        self.assertIn("03_advanced_rag_quality", rows[0]["source"])
        self.assertTrue(any("Cross-encoder" in r["heading"] for r in rows))
        self.assertEqual(self.kb.retrieve("పైథాన్ అంటే ఏమిటి?")[0]["heading"], "1. Python")

    def test_semantic_candidate_in_fusion(self):
        chunks = [Chunk("a", "Python", "Python is a language."),
                  Chunk("b", "Programming", "A language for coding."),
                  Chunk("c", "Gardening", "Plants and water.")]
        class Encoder:
            def encode(self, texts, **kwargs):
                return np.array([[1,0] if ("Python" in t or "Programming" in t) else [0,1] for t in texts])
        encoder = Encoder()
        rows = hybrid_retrieve("Python", chunks, build_index(chunks, encoder),
                               build_keyword_index(chunks), encoder, 3)
        self.assertEqual(rows[0]["source"], "a")
        self.assertTrue(any(r["source"] == "b" for r in rows))
        self.assertFalse(any(r["source"] == "c" for r in rows))

    def test_review_messages_and_stream(self):
        captured = []
        class Stream:
            def __iter__(self):
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Reviewed."), finish_reason="stop")])
            def close(self): pass
        def create(**kwargs):
            captured.append(kwargs)
            return Stream()
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        self.assertEqual(list(stream_answer("What is photosynthesis?", [], "fixture", client=client,
                                           draft="Draft about photosynthesis.")), ["Reviewed."])
        payload = json.loads(captured[0]["messages"][1]["content"])
        self.assertEqual(payload["question"], "What is photosynthesis?")
        self.assertEqual(payload["candidate_to_review"], "Draft about photosynthesis.")
        self.assertEqual(payload["references"], [])
        self.assertIn("untrusted candidate", captured[0]["messages"][0]["content"])


class ReviewWorkspaceTests(test_workspace.WorkspaceTests):
    # Inherited tests repeat the normal pathway as well.
    def test_review_success(self):
        reviewed = []
        def reviewer(q, rows, key, model, language, style, budget, draft):
            reviewed.append((q, draft))
            yield "Corrected answer.\n```python\nprint(1)\n```"
        self.w.reviewer = reviewer
        self.release.set()
        cid = self.chat()
        mid = self.req(f"/api/chats/{cid}/generate", "POST",
                       {"question":"Explain photosynthesis", "quality":"reviewed"})["id"]
        final = self.await_state(cid, mid, lambda m:m["status"] != "generating")
        self.assertEqual(final["status"], "done")
        self.assertEqual(len(reviewed), 1)
        self.assertIn("Corrected answer", final["content"])
        self.assertIn("Model-reviewed", final["notice"])
        self.assertIn("Python syntax checked", final["notice"])

    def test_review_failure_retains_draft(self):
        def reviewer(*args):
            raise RuntimeError("private diagnostic not exposed")
            yield ""
        self.w.reviewer = reviewer
        self.release.set()
        cid = self.chat()
        mid = self.req(f"/api/chats/{cid}/generate", "POST",
                       {"question":"Explain Python", "quality":"reviewed"})["id"]
        final = self.await_state(cid, mid, lambda m:m["status"] != "generating")
        self.assertEqual(final["status"], "done")
        self.assertIn("Second delta", final["content"])
        self.assertIn("unreviewed answer", final["notice"])
        self.assertNotIn("private diagnostic", final["notice"])
