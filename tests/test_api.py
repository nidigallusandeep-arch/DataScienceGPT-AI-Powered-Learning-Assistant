"""Integration tests: real retrieval, isolated DB, test-only streaming provider."""
import json
import time
import threading
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from server import create_app
from reportlab.pdfgen import canvas


def test_provider(question,sources,history,key,model,language,style):
    # Deterministic transport fixture ONLY in tests. No production dummy answers.
    words=["## Test response\n\n","Retrieved **Python**. [S1]\n\n",
           "```python\n","def example():\n","    return 42\n","```\n"]
    for token in words:
        time.sleep(.07)
        yield token


def events(res):
    assert res.status_code==200,res.text
    return [json.loads(line) for line in res.text.splitlines()]


def main():
    with TemporaryDirectory() as root:
        app=create_app(root,stream_factory=test_provider)
        c=TestClient(app)
        assert c.get("/api/state").status_code==200
        cid=c.post("/api/chats",json={}).json()["id"]
        response=events(c.post(f"/api/chats/{cid}/generate",json={"question":"What is Python?","mode":"fast","api_key":"fixture-only"}))
        assert response[-1]["status"]=="complete"
        assert len([event for event in response if event["type"]=="delta"])>=5
        assert any(event["type"]=="sources" and event["sources"] for event in response)
        chat=c.get(f"/api/chats/{cid}").json()
        assert chat["messages"][1]["content"].startswith("## Test response")
        user,assistant=chat["messages"]
        assert c.patch(f"/api/chats/{cid}",json={"title":"My Python lesson"}).status_code==200
        assert c.get("/api/chats").json()[0]["title"]=="My Python lesson"
        c2=TestClient(create_app(root,stream_factory=test_provider),cookies=c.cookies)
        assert c2.get(f"/api/chats/{cid}").json()["messages"][1]["content"].startswith("## Test response")
        outsider=TestClient(app)
        outsider.get("/api/state")
        assert outsider.get(f"/api/chats/{cid}").status_code==404
        # Use the first server instance for mutations.
        result=events(c.post(f"/api/chats/{cid}/generate",json={"edit_id":user["id"],"question":"Explain RAG","api_key":"fixture-only"}))
        assert result[-1]["status"]=="complete"
        current=c.get(f"/api/chats/{cid}").json()["messages"]
        assert len(current)==2 and current[0]["content"]=="Explain RAG"
        old=current[1]["id"]
        result=events(c.post(f"/api/chats/{cid}/generate",json={"regenerate_id":old,"api_key":"fixture-only"}))
        assert result[-1]["status"]=="complete"
        assert c.get(f"/api/chats/{cid}").json()["messages"][-1]["id"]!=old
        # Cancel an active provider response in a separate request.
        result_holder={}
        def generate():
            result_holder["events"]=events(c.post(f"/api/chats/{cid}/generate",json={"question":"Python","api_key":"fixture-only"}))
        thread=threading.Thread(target=generate)
        thread.start()
        deadline=time.monotonic()+4
        while time.monotonic()<deadline:
            if c.get(f"/api/chats/{cid}").json()["messages"][-1]["status"]=="generating":
                break
            time.sleep(.02)
        assert c.post(f"/api/chats/{cid}/stop",json={}).status_code==200
        thread.join(5)
        assert result_holder["events"][-1]["status"]=="stopped"
        assert c.get(f"/api/chats/{cid}").json()["messages"][-1]["status"]=="stopped"
        # PDF fixture with real extractable text and genuine page metadata.
        buf=BytesIO();pdf=canvas.Canvas(buf)
        pdf.drawString(40,700,"Premiumtesttopic is a Python workflow.");pdf.showPage()
        pdf.drawString(40,700,"Secondpagetopic uses NumPy arrays.");pdf.save()
        upload=c.post("/api/library",files=[("files",("notes.pdf",buf.getvalue(),"application/pdf")),
                                          ("files",("other.md",b"# Extra topic\nExtraexample is a workflow.","text/markdown"))])
        assert upload.status_code==200,upload.text
        cid2=c.post("/api/chats",json={}).json()["id"]
        result=events(c.post(f"/api/chats/{cid2}/generate",json={"question":"Secondpagetopic NumPy","api_key":""}))
        assert result[-1]["status"]=="local"
        src=[e for e in result if e["type"]=="sources"][0]["sources"]
        assert any(s["page"]==2 and s["name"]=="notes.pdf" for s in src)
        result=events(c.post(f"/api/chats/{cid2}/generate",json={"question":"zzqxxnonexistentterm","api_key":"fixture-only"}))
        assert result[-1]["status"]=="unavailable"
        assert c.post("/api/library/reset",json={}).status_code==200
        assert c.delete(f"/api/chats/{cid2}").status_code==200
        assert c.get(f"/api/chats/{cid2}").status_code==404
        print("PASS: API stream, real retrieval, persistence, owner isolation, rename, edit, regenerate, stop, multi-file upload, PDF page citation, no-match, reset, delete")
if __name__=="__main__":main()
