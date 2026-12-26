"""Local FastAPI chat server. It retains the original RAG implementation."""
from pathlib import Path
import json
import os
import queue
import re
import threading
import time
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from knowledge import Knowledge, fallback, stream_groq, safe_error, LANGUAGE_RULES
from store import Store

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
# Preserve a locally configured Streamlit secret if .env is not configured.
try:
    import tomllib
    secret_path=ROOT/".streamlit"/"secrets.toml"
    if secret_path.is_file():
        secrets=tomllib.loads(secret_path.read_text(encoding="utf-8"))
        for name in ("GROQ_API_KEY","GROQ_MODEL"):
            if name not in os.environ and isinstance(secrets.get(name),str):
                os.environ[name]=secrets[name]
except Exception:
    pass
COOKIE = "dsgpt_session"
STYLES = {"Simple explanation","Detailed explanation","Interview preparation"}


class Turn(BaseModel):
    question: str | None = Field(default=None,max_length=4000)
    edit_id: str | None = None
    regenerate_id: str | None = None
    api_key: str = Field(default="",max_length=500)
    model: str = Field(default="",max_length=200)
    language: str = "English"
    style: str = "Simple explanation"
    mode: str = "fast"
    top_k: int = Field(default=6,ge=3,le=10)


class Rename(BaseModel):
    title: str = Field(min_length=1,max_length=100)


class Job:
    def __init__(self,store,owner,cid,mid,remove):
        self.store,self.owner,self.cid,self.mid,self.remove=store,owner,cid,mid,remove
        self.lock=threading.RLock()
        self.stopped=threading.Event()
        self.events=queue.Queue()
        self.content=""
        self.sources=[]
        self.closed=False
        self.last_save=0.0

    def emit(self,event,**fields):
        self.events.put({"type":event,**fields})

    def set_sources(self,sources,engine):
        with self.lock:
            if self.closed:return
            self.sources=sources
            self.store.save_response(self.owner,self.cid,self.mid,self.content,"generating",sources)
            self.emit("sources",sources=sources,engine=engine)

    def append(self,text):
        with self.lock:
            if self.closed:return False
            self.content+=text
            self.emit("delta",text=text)
            now=time.monotonic()
            if now-self.last_save>0.5:
                self.store.save_response(self.owner,self.cid,self.mid,self.content,"generating",self.sources)
                self.last_save=now
            return True

    def finish(self,status,error="",replacement=None):
        with self.lock:
            if self.closed:return False
            if status=="stopped":self.stopped.set()
            if replacement is not None:
                self.content=replacement
                self.emit("replace",text=replacement)
            if status=="complete":
                # Final panel lists sources the model actually cites, not every
                # candidate seen during retrieval. IDs stay stable.
                self.sources=cited_sources(self.content,self.sources)
            self.closed=True
            try:
                self.store.save_response(self.owner,self.cid,self.mid,self.content,status,self.sources,error)
                self.emit("done",id=self.mid,status=status,error=error)
            finally:
                self.remove(self)
            return True


def cited_sources(answer, sources):
    """Return only retrieved sources explicitly cited in the final answer.
    A citation is an attribution, not a proof of factual correctness."""
    prose=re.sub(r"```[\s\S]*?```|~~~[\s\S]*?~~~","",answer)
    cited=set()
    for group in re.findall(r"\[([^\[\]\n]{1,80})\]",prose):
        if re.fullmatch(r"\s*S\d+(?:\s*[,;]\s*S\d+)*\s*",group,re.I):
            cited.update(s.upper() for s in re.findall(r"S\d+",group,re.I))
    return [s for s in sources if s["id"].upper() in cited]


def create_app(runtime=None,stream_factory=stream_groq):
    runtime=Path(runtime or ROOT/"runtime")
    store=Store(runtime/"chats.sqlite3")
    store.recover()
    knowledge=Knowledge(runtime/"uploads")
    jobs={}
    job_lock=threading.RLock()
    app=FastAPI(title="DataScienceGPT",docs_url=None,redoc_url=None,openapi_url=None)
    app.state.store=store
    app.state.knowledge=knowledge
    app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")

    @app.middleware("http")
    async def session(request,call_next):
        owner=request.cookies.get(COOKIE,"")
        is_new=not re.fullmatch(r"[a-f0-9]{32}",owner)
        if is_new:owner=uuid.uuid4().hex
        request.state.owner=owner
        # Same-origin state-changing requests, by default local use only.
        origin=request.headers.get("origin")
        expected=f"{request.url.scheme}://{request.url.netloc}"
        if request.method not in {"GET","HEAD","OPTIONS"} and origin and origin!=expected:
            return JSONResponse({"detail":"Cross-origin request rejected."},status_code=403)
        length=request.headers.get("content-length","")
        if length.isdigit() and int(length)>45*1024*1024:
            return JSONResponse({"detail":"Upload exceeds the size limit."},status_code=413)
        response=await call_next(request)
        if is_new:
            response.set_cookie(COOKIE,owner,httponly=True,samesite="strict",max_age=365*86400,
                                secure=request.url.scheme=="https")
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        response.headers["Cache-Control"]="no-store"
        response.headers["Content-Security-Policy"]=(
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; "
            "frame-ancestors 'self' http://localhost:8501 http://127.0.0.1:8501"
        )
        return response

    @app.exception_handler(KeyError)
    async def not_found(request,exc):
        return JSONResponse({"detail":"Conversation not found."},status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request,exc):
        return JSONResponse({"detail":str(exc)},status_code=400)

    def remove(job):
        with job_lock:
            if jobs.get((job.owner,job.cid)) is job:
                jobs.pop((job.owner,job.cid),None)

    @app.get("/")
    def home():
        return FileResponse(ROOT/"static"/"index.html")

    @app.get("/api/state")
    def state(request:Request,mode:str="fast"):
        owner=request.state.owner
        return {"chats":store.list(owner),"knowledge":knowledge.status(owner,mode),
                "server_key":bool(os.getenv("GROQ_API_KEY","").strip()),
                "default_model":os.getenv("GROQ_MODEL","openai/gpt-oss-20b")}

    @app.get("/api/chats")
    def list_chats(request:Request):
        return store.list(request.state.owner)

    @app.post("/api/chats")
    def new_chat(request:Request):
        cid=store.new(request.state.owner)
        return store.get(request.state.owner,cid)

    @app.get("/api/chats/{cid}")
    def get_chat(cid:str,request:Request):
        return store.get(request.state.owner,cid)

    @app.get("/api/chats/{cid}/progress/{mid}")
    def progress(cid:str,mid:str,request:Request):
        chat=store.get(request.state.owner,cid)
        message=next((m for m in chat["messages"] if m["id"]==mid and m["role"]=="assistant"),None)
        if message is None:
            raise KeyError("Message not found.")
        return message

    @app.patch("/api/chats/{cid}")
    def rename(cid:str,body:Rename,request:Request):
        title=body.title.strip()
        if not title:raise ValueError("Title cannot be empty.")
        store.rename(request.state.owner,cid,title)
        return {"ok":True}

    @app.delete("/api/chats/{cid}")
    def delete(cid:str,request:Request):
        owner=request.state.owner
        with job_lock:job=jobs.get((owner,cid))
        if job:job.finish("stopped")
        store.delete(owner,cid)
        return {"ok":True}

    @app.post("/api/chats/{cid}/stop")
    def stop(cid:str,request:Request):
        owner=request.state.owner
        store.get(owner,cid)
        with job_lock:job=jobs.get((owner,cid))
        if job:job.finish("stopped")
        return {"ok":True}

    @app.post("/api/library")
    async def upload(request:Request,files:list[UploadFile]=File(...)):
        items=[];total=0
        if len(files)>50:raise ValueError("Upload at most 50 documents at a time.")
        for file in files:
            parts=[]
            while True:
                block=await file.read(1024*1024)
                if not block:break
                total+=len(block)
                if total>40*1024*1024:
                    raise ValueError("Upload limit is 40 MB.")
                parts.append(block)
            items.append((file.filename or "document.txt",b"".join(parts)))
            await file.close()
        return knowledge.upload(request.state.owner,items)

    @app.post("/api/library/reset")
    def reset(request:Request):
        knowledge.reset(request.state.owner)
        return knowledge.status(request.state.owner)

    def worker(job,question,history,body,api_key,model):
        iterator=None
        try:
            job.emit("phase",text="Retrieving relevant knowledge…")
            kb=knowledge.build(job.owner,body.mode)
            if job.stopped.is_set():return
            search_question=question
            followup=bool(re.search(r"\b(it|this|that|they|them|previous|above)\b",question.lower()) or
                          re.match(r"^(why[? ]*$|how[? ]*$|more\b|continue\b|examples?\b|what about\b|in simple\b)",question.lower()))
            if followup:
                prior=[m["content"] for m in history if m["role"]=="user"]
                if prior:search_question=prior[-1]+"\n"+question
            sources=knowledge.retrieve(kb,search_question,body.top_k)
            job.set_sources(sources,kb.engine)
            if job.stopped.is_set():return
            if not sources:
                job.finish("unavailable",replacement=fallback([]))
                return
            if not api_key:
                job.finish("local",error="Add your Groq API key in Settings for AI explanations.",replacement=fallback(sources))
                return
            job.emit("phase",text="Generating answer…")
            iterator=iter(stream_factory(question,sources,history,api_key,model,body.language,body.style))
            for delta in iterator:
                if job.stopped.is_set() or not job.append(delta):
                    break
            if job.stopped.is_set():return
            if not job.content.strip():
                raise RuntimeError("Empty model response")
            # If the model violates the chosen English language, retry once without prior history.
            if body.language=="English" and re.search(r"[\u0c00-\u0c7f\u0900-\u097f]",job.content):
                job.emit("phase",text="Correcting answer language…")
                correction=""
                for delta in stream_factory(question,sources,[],api_key,model,body.language,body.style):
                    if job.stopped.is_set():return
                    correction+=delta
                if correction.strip() and not re.search(r"[\u0c00-\u0c7f\u0900-\u097f]",correction):
                    job.finish("complete",replacement=correction)
                else:
                    job.finish("error",error="Model did not follow the selected language. Retry or choose a different model.",
                               replacement=fallback(sources))
                return
            job.finish("complete")
        except Exception as exc:
            if not job.stopped.is_set():
                replacement=None if job.content else fallback(job.sources) if job.sources else "Unable to complete the request."
                job.finish("error",error=safe_error(exc),replacement=replacement)
        finally:
            if iterator is not None and hasattr(iterator,"close"):
                try:iterator.close()
                except Exception:pass

    @app.post("/api/chats/{cid}/generate")
    def generate(cid:str,body:Turn,request:Request,poll:bool=False):
        owner=request.state.owner
        if body.mode not in {"fast","hybrid"} or body.language not in LANGUAGE_RULES or body.style not in STYLES:
            raise ValueError("Invalid answer configuration.")
        if body.edit_id and body.regenerate_id:
            raise ValueError("Choose edit or regenerate, not both.")
        with job_lock:
            if (owner,cid) in jobs:
                raise HTTPException(409,"A response is already generating.")
            mid,question,history=store.start(owner,cid,body.question,body.edit_id,body.regenerate_id)
            job=Job(store,owner,cid,mid,remove)
            jobs[(owner,cid)]=job
        api_key=body.api_key.strip() or os.getenv("GROQ_API_KEY","").strip()
        model=body.model.strip() or os.getenv("GROQ_MODEL","openai/gpt-oss-20b")
        job.emit("start",id=mid)
        threading.Thread(target=worker,args=(job,question,history,body,api_key,model),daemon=True).start()
        if poll:
            # Cloud custom component queries persisted partial responses; no HTTP
            # streaming connection to a separate localhost service is required.
            return JSONResponse({"id":mid,"status":"generating"})
        def events():
            while True:
                try:event=job.events.get(timeout=7)
                except queue.Empty:
                    event={"type":"heartbeat"}
                yield json.dumps(event,ensure_ascii=False)+"\n"
                if event["type"]=="done":break
        return StreamingResponse(events(),media_type="application/x-ndjson",
                                 headers={"X-Accel-Buffering":"no"})

    return app


app=create_app()
