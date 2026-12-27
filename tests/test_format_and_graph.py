import json
import unittest
from types import SimpleNamespace
import importlib.util

from assistant import (
    AnswerDecoder, finish_answer, load_roadmap, stream_answer, normalize_answer,
)

class FormatTests(unittest.TestCase):
    def test_wrapped_tokens(self):
        original = 'Hello తెలుగు 😀\n\n```python\nprint("test")\n```'
        wrapper = json.dumps({"answer": original}, ensure_ascii=True)
        for width in [1, 2, 3, 10, 100]:
            decoder = AnswerDecoder()
            self.assertEqual("".join(decoder.feed(wrapper[i:i+width])
                                     for i in range(0, len(wrapper), width)) + decoder.finish(), original)

    def test_markdown_stream_unchanged(self):
        answer = '**A**\n\n```python\nprint("hello")\n```'
        decoder = AnswerDecoder()
        self.assertEqual("".join(decoder.feed(c) for c in answer)+decoder.finish(), answer)

    def test_legacy_format_and_cites(self):
        raw = json.dumps({"answer":"**Answer**\n\n`python\nprint('hi')\n`\n【S1】 【S99】"})
        result, cites = finish_answer(raw, [{"id":"S1"}])
        self.assertIn("```python\nprint('hi')\n```", result)
        self.assertNotIn('"answer"', result)
        self.assertIn("[S1]", result)
        self.assertNotIn("S99", result)
        self.assertEqual(cites, [{"id":"S1"}])

    def test_no_citations_when_sources_empty(self):
        result, cites = finish_answer("Unsupported 【S2】 [S99].", [])
        self.assertNotIn("S2", result)
        self.assertNotIn("S99", result)
        self.assertIn("General AI explanation", result)
        self.assertEqual(cites, [])

    def test_stream_decoder_integration(self):
        tokens = ['{', '"ans', 'wer": "', '**A**\\n', 'B', '"}']
        class Stream:
            def __iter__(self):
                for token in tokens:
                    yield SimpleNamespace(choices=[SimpleNamespace(
                        delta=SimpleNamespace(content=token), finish_reason=None)])
            def close(self): pass
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **args: Stream())))
        self.assertEqual("".join(stream_answer("Question", [], "fixture", client=client)), "**A**\nB")

    def test_graph_query_retrieval(self):
        kb = load_roadmap()
        q = "Design a multi-agent system using LangGraph that performs document retrieval, answer generation, validation and error recovery."
        rows = kb.retrieve(q, 3)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("02_langgraph_multi_agent" in row["source"] for row in rows))
        self.assertIn("TypedDict", " ".join(row["text"] for row in rows))
        self.assertIn("StateGraph", " ".join(row["text"] for row in rows))
        q = "Difference between KNN and SVM"
        rows = kb.retrieve(q,3)
        self.assertTrue(any("KNN" in r["heading"] for r in rows))
        self.assertTrue(any("Support Vector Machine" in r["heading"] for r in rows))

@unittest.skipUnless(importlib.util.find_spec("langgraph"), "Optional LangGraph package not installed")
class GraphTests(unittest.TestCase):
    def test_success(self):
        from examples.langgraph_rag import build_graph
        refs = [{"id":"S1","text":"Fixture"}]
        graph = build_graph(lambda q,k:refs,lambda q,s:"Supported [S1]",lambda q,a,s:True)
        result = graph.invoke({"question":"Test","attempts":0})
        self.assertTrue(result["approved"])
        self.assertEqual(result["attempts"],1)

    def test_bounded_recovery(self):
        from examples.langgraph_rag import build_graph
        refs = [{"id":"S1","text":"Fixture"}]
        calls = []
        def retrieve(q,k):
            calls.append(k)
            return refs
        graph = build_graph(retrieve,lambda q,s:"Draft [S1]",lambda q,a,s:False)
        result = graph.invoke({"question":"Test","attempts":0})
        self.assertFalse(result["approved"])
        self.assertEqual(result["attempts"],2)
        self.assertEqual(calls,[3,5])
        self.assertEqual(result["answer"],"")

    def test_no_match(self):
        from examples.langgraph_rag import build_graph
        graph = build_graph(lambda q,k:[],lambda q,s:self.fail("must not generate"),lambda q,a,s:False)
        result = graph.invoke({"question":"Test","attempts":0})
        self.assertFalse(result["approved"])
        self.assertEqual(result["answer"],"")
        self.assertEqual(result["attempts"],1)
