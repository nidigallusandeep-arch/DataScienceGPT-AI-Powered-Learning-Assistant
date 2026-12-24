"""Exercise the real backend through the exact in-process Cloud bridge."""
import base64
import time
import uuid
from tempfile import TemporaryDirectory

from cloud_bridge import dispatch
from server import create_app


def fixture(question,sources,history,key,model,language,style):
    # TEST ONLY — production uses Groq.
    for token in ["Python ","is ","a ","programming ","language. ","[S1]"]:
        time.sleep(.18)
        yield token


with TemporaryDirectory() as runtime:
    app=create_app(runtime,stream_factory=fixture)
    owner=uuid.uuid4().hex
    other=uuid.uuid4().hex

    def req(path,method="GET",body=None,files=None,who=owner,key=""):
        reply=dispatch(app,{
            "id":uuid.uuid4().hex,"method":method,"path":path,
            "body":body,"files":files
        },who,server_api_key=key)
        assert "status" in reply and "id" in reply
        return reply

    state=req("/api/state")["body"]
    assert state["chats"]==[]
    cid=req("/api/chats","POST",{})["body"]["id"]

    # No paid API key: real retrieval against the original roadmap, honest local excerpt.
    started=req(f"/api/chats/{cid}/generate","POST",{"question":"What is Python?"})
    assert started["status"]==200
    mid=started["body"]["id"]
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        message=req(f"/api/chats/{cid}/progress/{mid}")["body"]
        if message["status"]!="generating":break
        time.sleep(.1)
    assert message["status"]=="local",message
    assert "Retrieved passages" in message["content"] and message["sources"]
    assert req(f"/api/chats/{cid}",who=other)["status"]==404

    # Nonblocking start and progressive content snapshots with the fixture.
    started=req(f"/api/chats/{cid}/generate","POST",
                {"question":"Explain Python","api_key":"fixture-only"})
    mid=started["body"]["id"]
    contents=[]
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        message=req(f"/api/chats/{cid}/progress/{mid}")["body"]
        contents.append(message["content"])
        if message["status"]!="generating":break
        time.sleep(.08)
    assert message["status"]=="complete",message
    assert "programming language" in message["content"]
    assert len(set(contents))>=3,contents

    # Stop and regenerate (same backend operations as the original app).
    started=req(f"/api/chats/{cid}/generate","POST",
                {"question":"Python functions","api_key":"fixture-only"})
    mid=started["body"]["id"]
    assert req(f"/api/chats/{cid}/stop","POST",{})["status"]==200
    assert req(f"/api/chats/{cid}/progress/{mid}")["body"]["status"]=="stopped"
    renamed=req(f"/api/chats/{cid}","PATCH",{"title":"My Python notes"})
    assert renamed["status"]==200
    assert req("/api/chats")["body"][0]["title"]=="My Python notes"

    # Upload one real Markdown document via the base64 bridge.
    uploaded=req("/api/library","POST",files=[{
        "name":"test-notes.md","type":"text/markdown",
        "data":base64.b64encode(b"# UniqueCloudTopic\nA real document for cloud retrieval.").decode()
    }])
    assert uploaded["status"]==200,uploaded
    assert req("/api/library/reset","POST",{})["status"]==200
    assert req("https://example.com")["status"]==403
    assert req("/api/not-a-route")["status"]==403
    assert req(f"/api/chats/{cid}","DELETE")["status"]==200
    assert req(f"/api/chats/{cid}")["status"]==404
    print("PASS: Cloud bridge, real corpus lookup, incremental polling, stop, session isolation, rename, upload/reset, delete, route validation.")
