import time
import unittest
import uuid
from threading import Event
from workspace import Workspace

class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.release = Event()
        def stream(q, rows, key, model, language, style, budget):
            self.calls.append((q, rows, budget))
            yield "First actual provider fixture delta. "
            self.release.wait(2)
            yield "Second delta." + (" [S1]" if rows else "")
        self.w = Workspace(generator=stream)
    def req(self, path, method="GET", body=None, key="test-key", expect=200, files=None):
        result = self.w.dispatch({"id": uuid.uuid4().hex,"path":path,"method":method,"body":body,"files":files},key)
        self.assertEqual(result["status"],expect,result)
        return result["body"]
    def chat(self):
        return self.req("/api/chats","POST")["id"]
    def await_state(self,cid,mid,check):
        for _ in range(200):
            m=self.req(f"/api/chats/{cid}/progress/{mid}")
            if check(m): return m
            time.sleep(.01)
        self.fail("Timed out")
    def test_stream_and_general(self):
        cid=self.chat()
        mid=self.req(f"/api/chats/{cid}/generate","POST",{"question":"What is F_score?"})["id"]
        partial=self.await_state(cid,mid,lambda m:bool(m["content"]))
        self.assertEqual(partial["status"],"generating")
        self.assertIn("First",partial["content"])
        self.release.set()
        final=self.await_state(cid,mid,lambda m:m["status"]!="generating")
        self.assertEqual(final["status"],"done",final)
        self.assertTrue(final["sources"])
        self.assertEqual(self.calls[0][2],3000)
        mid=self.req(f"/api/chats/{cid}/generate","POST",{"question":"What is photosynthesis?"})["id"]
        final=self.await_state(cid,mid,lambda m:m["status"]!="generating")
        self.assertIn("General AI explanation",final["content"])
        self.assertEqual(self.calls[1][0],"What is photosynthesis?")
        self.assertEqual(self.calls[1][1],[])
    def test_stop_edit_rename(self):
        cid=self.chat()
        path=f"/api/chats/{cid}"
        mid=self.req(path+"/generate","POST",{"question":"Explain Python"})["id"]
        self.await_state(cid,mid,lambda m:bool(m["content"]))
        self.req(path+"/stop","POST")
        self.release.set()
        final=self.await_state(cid,mid,lambda m:m["status"]!="generating")
        self.assertEqual(final["status"],"stopped")
        chat=self.req(path)
        user_id=chat["messages"][0]["id"]
        mid=self.req(path+"/generate","POST",{"question":"Explain RAG","edit_id":user_id})["id"]
        self.await_state(cid,mid,lambda m:m["status"]!="generating")
        self.assertEqual(len(self.req(path)["messages"]),2)
        mid=self.req(path+"/generate","POST",{"regenerate_id":mid})["id"]
        self.await_state(cid,mid,lambda m:m["status"]!="generating")
        self.req(path,"PATCH",{"title":"My study chat"})
        self.assertEqual(self.req("/api/state")["chats"][0]["title"],"My study chat")
        self.req(path,"DELETE")
        self.assertEqual(self.req("/api/state")["chats"],[])
    def test_missing_key_and_isolation(self):
        cid=self.chat()
        self.req(f"/api/chats/{cid}/generate","POST",{"question":"Hello"},key="",expect=400)
        self.assertEqual(self.req(f"/api/chats/{cid}")["messages"],[])
        other=Workspace()
        res=other.dispatch({"id":uuid.uuid4().hex,"path":f"/api/chats/{cid}"})
        self.assertEqual(res["status"],404)
