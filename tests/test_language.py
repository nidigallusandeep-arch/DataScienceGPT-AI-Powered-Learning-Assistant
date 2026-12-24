"""Language correction, missing information and honest API failure."""
import json
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from server import create_app


def events(response):
    assert response.status_code==200,response.text
    return [json.loads(line) for line in response.text.splitlines()]

def provider():
    calls=[]
    def stream(question,sources,history,key,model,language,style):
        calls.append(language)
        if len(calls)==1:
            yield "తెలుగు సమాధానం"
        else:
            yield "Python is a programming language. [S1]"
    return stream,calls

with TemporaryDirectory() as temp:
    stream,calls=provider()
    c=TestClient(create_app(temp,stream_factory=stream));c.get("/api/state")
    cid=c.post("/api/chats",json={}).json()["id"]
    result=events(c.post(f"/api/chats/{cid}/generate",json={"question":"What is Python?","api_key":"test-key","language":"English"}))
    assert calls==["English","English"]
    assert result[-1]["status"]=="complete"
    reply=c.get(f"/api/chats/{cid}").json()["messages"][-1]
    assert reply["content"]=="Python is a programming language. [S1]"
    assert c.post("/api/library",files=[("files",("broken.zip",b"not a zip","application/zip"))]).status_code==400
    assert c.post(f"/api/chats/{cid}/generate",json={"question":"Python","language":"bad"}).status_code==400
    print("PASS: English correction retry and malformed-input validation")
