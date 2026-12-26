"""Run from the project root: PYTHONPATH=. python tests/test_retrieval_quality.py.
Uses the real roadmap; provider and embedder fixtures are confined to tests.
"""
from tempfile import TemporaryDirectory
import re
import time
import numpy as np
from fastapi.testclient import TestClient
from knowledge import Knowledge, prompt_messages
from rag_core import build_index, tokens
from server import create_app, cited_sources

QUESTION = "Why Python is the go-to language for machine learning and generative AI?"
OWNER = "a"*32


class TestEncoder:
    # Local deterministic bag-of-topics fixture, NOT a real semantic model.
    def encode(self,texts,**kwargs):
        vocab=("python","machine_learning","generative_ai","rag","sql","knn","svm")
        return np.array([[tokens(t).count(w) for w in vocab] for t in texts],dtype=np.float32)


def main():
    with TemporaryDirectory() as root:
        knowledge=Knowledge(root)
        kb=knowledge.build(OWNER,"fast")
        rows=knowledge.retrieve(kb,QUESTION,6)
        assert rows and all(s["source"]=="roadmap_additions/01_python_for_ml_and_genai.md" for s in rows), rows
        assert any("PyTorch" in r["text"] and "scikit-learn" in r["text"] for r in rows), rows
        for q in ("What is Python?","What is Pyhon?"):
            r=knowledge.retrieve(kb,q,6)
            assert r[0]["heading"]=="1. Python",r
            assert "Definition:" in r[0]["text"]
        assert knowledge.retrieve(kb,"What is RAG?",6)[0]["heading"]=="1. RAG"
        comparison=knowledge.retrieve(kb,"Difference between KNN and SVM",6)
        assert any("KNN" in s["heading"] for s in comparison)
        assert any("Support Vector Machine" in s["heading"] for s in comparison)
        assert not knowledge.retrieve(kb,"zzqxxnonexistentterm",6)
        assert not knowledge.retrieve(kb,"What is photosynthesis?",6)

        encoder=TestEncoder()
        kb.vector=build_index(kb.chunks,encoder)
        kb.encoder=encoder
        rows_hybrid=knowledge.retrieve(kb,QUESTION,6)
        assert rows_hybrid and all("01_python_for_ml_and_genai.md" in s["source"] for s in rows_hybrid)
        assert knowledge.retrieve(kb,"What is Python?",6)[0]["heading"]=="1. Python"

        # Make sure the built-in supplement does not leak into user uploads.
        knowledge.upload(OWNER,[("custom.md",b"# Garden watering\nWater seedlings gently.")])
        custom=knowledge.build(OWNER,"fast")
        assert not knowledge.retrieve(custom,QUESTION,6)
        assert knowledge.retrieve(custom,"Garden watering",6)
        knowledge.reset(OWNER)
        assert knowledge.retrieve(knowledge.build(OWNER,"fast"),QUESTION,6)

        prompt=prompt_messages(QUESTION,rows,[],"English","Simple explanation")
        assert "General explanation (not from the knowledge base)" in prompt[0]["content"]
        assert "[S1]" in prompt[-1]["content"]
        assert cited_sources("Explanation [S1, S2]. [S99]",rows)==rows[:2]
        assert not cited_sources("General explanation without references.",rows)
        assert not cited_sources("```python\nprint('[S1]')\n```",rows)
    print("PASS: actual roadmap; exact query, typo, definitions, comparison, no-match, hybrid fixture, upload isolation, prompt and citation filtering")

    with TemporaryDirectory() as root:
        def fixture(question,sources,history,key,model,language,style):
            assert sources and all("01_python_for_ml_and_genai.md" in s["source"] for s in sources)
            yield "Python has useful AI libraries. "
            time.sleep(.1)
            yield "[S1]"
        client=TestClient(create_app(root,stream_factory=fixture))
        client.get("/api/state")
        cid=client.post("/api/chats",json={}).json()["id"]
        started=client.post(f"/api/chats/{cid}/generate?poll=true",json={"question":QUESTION,"api_key":"fixture-only"})
        assert started.status_code==200,started.text
        mid=started.json()["id"]
        for _ in range(100):
            answer=client.get(f"/api/chats/{cid}/progress/{mid}").json()
            if answer["status"]!="generating":break
            time.sleep(.05)
        assert answer["status"]=="complete",answer
        assert len(answer["sources"])==1 and answer["sources"][0]["id"]=="S1"
        assert "Python has useful AI libraries" in answer["content"]
    print("PASS: progressive Cloud API generation with test-only provider; only cited passages persist")


if __name__=="__main__":
    main()
