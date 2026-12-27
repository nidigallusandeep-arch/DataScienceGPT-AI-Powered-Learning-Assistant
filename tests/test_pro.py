import json
import unittest
from threading import Event
import uuid
import time
import httpx
from quality import answer_issues, static_diagnostics, code_notice
from assistant import curated_example, fit_sources, build_messages, finish_answer
from web_search import search_web
from workspace import Workspace

class StaticTests(unittest.TestCase):
    def test_detect_hallucinated_import_and_name(self):
        answer = '''```python
from langgraph.prebuilt import create_retriever_node, create_llm_node
result = missing_function(1)
vector_store.docsearch.search("query")
```'''
        warnings = answer_issues(answer)
        self.assertTrue(any("Unsupported LangGraph" in w for w in warnings))
        self.assertTrue(any("missing_function" in w for w in warnings))
        self.assertTrue(any("docsearch" in w for w in warnings))

    def test_combined_snippets(self):
        answer = '```python\nimport math\n```\nExplanation\n```python\nprint(math.sqrt(4))\n```'
        self.assertEqual(static_diagnostics(answer), [])
        self.assertFalse(answer_issues('```python\nraise RuntimeError("never run")\n```'))
        self.assertIn("not been tested", code_notice(answer))

    def test_reference_budget(self):
        example = curated_example("Design an agentic RAG with LangGraph and runnable Python code")
        self.assertIsNotNone(example)
        self.assertIn("add_conditional_edges", example["text"])
        self.assertIsNone(curated_example("Explain LangGraph"))
        rows = fit_sources([example, {"source":"x","heading":"H","text":"a"*8000}])
        self.assertEqual(len(rows[0]["text"]),len(example["text"]))
        self.assertEqual(sum(len(r["text"]) for r in rows),6400)
        payload = json.loads(build_messages("Explain",rows)[1]["content"])
        self.assertEqual(payload["references"][0]["kind"],"example")
        text, cited = finish_answer("A [S2] and [S99]", rows)
        self.assertEqual([r["id"] for r in cited], ["S2"])

class WebTests(unittest.TestCase):
    def test_web_http_schema(self):
        def handler(req):
            self.assertEqual(str(req.url), "https://api.tavily.com/search")
            self.assertEqual(req.headers["Authorization"], "Bearer fake")
            self.assertEqual(json.loads(req.content)["query"], "Current weather?")
            self.assertFalse(json.loads(req.content)["auto_parameters"])
            return httpx.Response(200, json={"results":[
                {"url":"https://example.com/page","title":"Weather","content":"Test snippet"},
                {"url":"javascript:alert(1)","title":"Bad","content":"Do not use"},
                {"url":"https://example.com/page","title":"Duplicate","content":"Duplicate"}]})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            rows = search_web("Current weather?", "fake", client=client)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["kind"],"web")
        self.assertEqual(rows[0]["url"],"https://example.com/page")

class WorkspaceProTests(unittest.TestCase):
    def run_chat(self, generator, reviewer=None, search=None, **options):
        w = Workspace(generator=generator, reviewer=reviewer, web_searcher=search)
        def req(path, method="GET", body=None):
            r=w.dispatch({"id":uuid.uuid4().hex,"method":method,"path":path,"body":body}, "test", web_key="test-web")
            self.assertEqual(r["status"],200,r)
            return r["body"]
        cid=req("/api/chats","POST")["id"]
        mid=req(f"/api/chats/{cid}/generate","POST",dict(question="What is photosynthesis?", **options))["id"]
        for _ in range(300):
            m=req(f"/api/chats/{cid}/progress/{mid}")
            if m["status"] != "generating": return m
            time.sleep(.01)
        self.fail("timed out")

    def test_smart_repair_only_when_warning(self):
        calls=[]
        def bad(*a): yield '```python\nprint(undefined_name)\n```'
        def repair(*a):
            calls.append(a[-1]); yield '```python\nprint(42)\n```'
        m=self.run_chat(bad,repair,quality="repair")
        self.assertEqual(len(calls),1)
        self.assertIn("print(42)",m["content"])
        def good(*a): yield "A normal answer."
        m=self.run_chat(good,repair,quality="repair")
        self.assertEqual(len(calls),1)

    def test_web_opt_in_and_failure(self):
        sent=[]
        def search(q,key):
            sent.append(q)
            return [{"source":"https://example.com","url":"https://example.com","heading":"Example","text":"Snippet","kind":"web"}]
        def generate(q,rows,*args):
            yield "Answer [S1]" if rows else "General answer."
        m=self.run_chat(generate,search=search,web=False)
        self.assertFalse(sent)
        m=self.run_chat(generate,search=search,web=True)
        self.assertEqual(sent,["What is photosynthesis?"])
        self.assertEqual(m["sources"][0]["kind"],"web")
        def fail(*a): raise RuntimeError("secret")
        m=self.run_chat(generate,search=fail,web=True)
        self.assertEqual(m["status"],"done")
        self.assertIn("web search unavailable",m["notice"])
        self.assertNotIn("secret",m["notice"])

class AgenticGraphTests(unittest.TestCase):
    def test_graph_approved_and_bounded_recovery(self):
        from examples.agentic_hybrid import build_agent
        rows=[{"id":"S1","text":"evidence"}]
        graph=build_agent(lambda q,k:rows,lambda q,s:"Answer",lambda q,a,s:True)
        result=graph.invoke({"question":"Test"})
        self.assertTrue(result["supported"])
        self.assertEqual(result["attempts"],1)
        queries=[]
        calls=[]
        def retrieve(q,k):
            queries.append(q); return rows
        def generate(q,s):
            calls.append(s); return "General" if not s else "Draft"
        graph=build_agent(retrieve,generate,lambda *args:False)
        result=graph.invoke({"question":"Test"})
        self.assertEqual(result["attempts"],2)
        self.assertNotEqual(queries[0],queries[1])
        self.assertEqual(result["answer"],"General")
        self.assertFalse(result["supported"])
        self.assertEqual(len(calls),3)

    def test_no_match_general_only_once(self):
        from examples.agentic_hybrid import build_agent
        calls=[]
        def generate(q,rows):
            calls.append(rows); return "General"
        graph=build_agent(lambda q,k:[],generate,lambda *a:False)
        result=graph.invoke({"question":"Test"})
        self.assertEqual(calls,[[]])
        self.assertEqual(result["answer"],"General")
        self.assertEqual(result["attempts"],2)
