"""Adapter around the original FAISS/BM25 RAG implementation."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import io
import re
import threading
import zipfile

from rag_core import (
    EMBEDDING_MODEL, read_zip, make_chunks, build_index,
    build_keyword_index, hybrid_retrieve, keyword_retrieve, SYSTEM_PROMPT
)

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "data" / "Data_Science_GenAI_Master_Roadmap_With_Definitions.zip"
ADDITIONS = ROOT / "roadmap_additions"


def _builtin_additions(path):
    # Supplements belong only to the built-in roadmap, not to uploaded
    # private documents. Keep the user's original dataset ZIP unchanged.
    if path != DEFAULT:
        return []
    return [(f"roadmap_additions/{file.name}",file.read_text(encoding="utf-8"))
            for file in sorted(ADDITIONS.glob("*.md")) if file.is_file()]


def _fingerprint(path, blob, additions=None):
    digest=hashlib.sha256(blob)
    for name,content in (_builtin_additions(path) if additions is None else additions):
        digest.update(name.encode("utf-8"))
        digest.update(content.encode("utf-8"))
    return digest.hexdigest()


@dataclass
class KB:
    documents: int
    chunks: list
    keywords: dict
    vector: dict | None
    encoder: object | None
    engine: str
    warnings: list


class Knowledge:
    def __init__(self, runtime):
        self.runtime = Path(runtime)
        self.runtime.mkdir(parents=True,exist_ok=True)
        self.cache = {}
        self.lock = threading.RLock()
        self.embed_lock = threading.Lock()
        self.embedder = None

    def path(self, owner):
        return self.runtime / (owner+".zip")

    def files(self, owner):
        uploaded = self.path(owner)
        return uploaded if uploaded.is_file() else DEFAULT

    def status(self, owner, mode="fast"):
        path = self.files(owner)
        if not path.exists():
            return {"ready":False,"dataset":path.name,"documents":0,"chunks":0,"engine":"Not indexed"}
        key = (_fingerprint(path,path.read_bytes()),mode)
        with self.lock:
            kb = self.cache.get((owner,key))
        return {"ready":bool(kb),"dataset":"Uploaded knowledge base" if path!=DEFAULT else "Data Science & Gen AI roadmap",
                "documents":kb.documents if kb else 0,"chunks":len(kb.chunks) if kb else 0,
                "engine":kb.engine if kb else "Auto-indexes on first question",
                "warnings":kb.warnings if kb else []}

    def _clear(self,owner):
        for k in list(self.cache):
            if k[0]==owner:
                self.cache.pop(k,None)

    def upload(self,owner,items):
        if not items:
            raise ValueError("Select a ZIP or documents.")
        total = sum(len(data) for _,data in items)
        if total>40*1024*1024:
            raise ValueError("Upload limit is 40 MB.")
        if len(items)==1 and Path(items[0][0]).suffix.lower()==".zip":
            blob = items[0][1]
        else:
            out = io.BytesIO()
            with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
                for i,(name,data) in enumerate(items):
                    suffix=Path(name).suffix.lower()
                    if suffix not in {".pdf",".md",".txt",".docx",".py"}:
                        raise ValueError("Upload PDF, Markdown, TXT, DOCX, Python, or a single ZIP.")
                    z.writestr(f"document_{i+1}/{Path(name).name}",data)
            blob=out.getvalue()
        try:
            docs,warnings=read_zip(blob)
        except zipfile.BadZipFile:
            raise ValueError("Invalid or corrupted ZIP file.") from None
        chunks=make_chunks(docs)
        if not chunks:
            raise ValueError("No searchable text found. Scanned PDFs may require OCR.")
        kb=KB(len({source for source,_ in docs}),chunks,build_keyword_index(chunks),
              None,None,"BM25 + topic reranking",warnings)
        with self.lock:
            tmp=self.path(owner).with_suffix(".tmp")
            tmp.write_bytes(blob)
            tmp.replace(self.path(owner))
            self._clear(owner)
            self.cache[(owner,(hashlib.sha256(blob).hexdigest(),"fast"))]=kb
        return self.status(owner)

    def reset(self,owner):
        with self.lock:
            self.path(owner).unlink(missing_ok=True)
            self._clear(owner)

    def build(self,owner,mode):
        path=self.files(owner)
        blob=path.read_bytes()
        additions=_builtin_additions(path)
        key=(owner,(_fingerprint(path,blob,additions),mode))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        try:
            docs,warnings=read_zip(blob)
        except zipfile.BadZipFile:
            raise ValueError("Invalid or corrupted ZIP file.") from None
        docs.extend(additions)
        chunks=make_chunks(docs)
        if not chunks:
            raise ValueError("No searchable document text. Scanned documents require OCR.")
        keyword=build_keyword_index(chunks)
        encoder=vector=None
        engine="BM25 + topic reranking"
        if mode=="hybrid":
            try:
                with self.embed_lock:
                    if self.embedder is None:
                        from sentence_transformers import SentenceTransformer
                        self.embedder=SentenceTransformer(EMBEDDING_MODEL,device="cpu")
                    encoder=self.embedder
                    vector=build_index(chunks,encoder)
                engine=vector["engine"]+" + BM25 + topic reranking"
            except Exception:
                encoder=vector=None
                warnings.append("Semantic index unavailable; using BM25 with topic reranking. Restart after fixing the model download to retry.")
        kb=KB(len({source for source,_ in docs}),chunks,keyword,vector,encoder,engine,warnings)
        with self.lock:
            self._clear(owner)
            self.cache[key]=kb
        return kb

    @staticmethod
    def retrieve(kb,question,top_k):
        try:
            results=hybrid_retrieve(question,kb.chunks,kb.vector,kb.keywords,kb.encoder,top_k)
        except Exception:
            results=keyword_retrieve(question,kb.chunks,kb.keywords,top_k)
        result=[]
        for record in results:
            i=len(result)+1
            src=record["source"]
            match=re.search(r" \(page (\d+)\)$",src)
            # Preserve original source path and actual page number when available.
            result.append({"id":f"S{i}","source":src,"name":Path(src[:match.start()] if match else src).name,
                           "page":int(match.group(1)) if match else None,
                           "heading":record["heading"],"text":record["text"]})
        return result


LANGUAGE_RULES={
    "English":"Respond in English only. Do not use Telugu or Hindi script outside a quoted user/code example.",
    "Telugu":"Respond primarily in Telugu; keep technical identifiers and code as-is.",
    "Hindi":"Respond primarily in Hindi; keep technical identifiers and code as-is.",
    "English + Telugu":"Explain in both English and Telugu, preserving technical identifiers."
}


def prompt_messages(question,sources,history,language,style):
    system=SYSTEM_PROMPT+"\nMANDATORY LANGUAGE: "+LANGUAGE_RULES[language]
    system+="\nReturn Markdown, not HTML. Give a direct answer in the chosen language. Use only exact provided citation IDs near supported claims. Never fabricate page numbers. If not supported, say what is missing. Do not include a Sources section; the interface displays cited passages separately."

    system += """
PERSONALITY AND RESPONSE RULES:

You are a professional Data Science and Generative AI tutor.

- Start directly with the answer.
- Use simple and professional language.
- Provide relevant explanations and practical examples.
- Avoid unnecessary introductions.
- Do not add lengthy notes about reference excerpts.
- Do not describe missing documents in a separate section.
- Cite relevant knowledge base information accurately.
- If general knowledge is necessary, label it briefly.
- Never invent citations or claim unsupported information
  comes from the knowledge base.
- Use bullet points instead of unnecessary large tables.
- Provide interview-ready answers when appropriate.
"""

    if style == "Simple explanation":
        system+="\nUse short paragraphs and simple words. Prefer a few bullets over a large table."
    elif style == "Detailed explanation":
        system+="\nExplain the concept, reasons, workflow and practical examples when appropriate."
    else:
        system+="\nStart with a concise interview-ready answer, then explain important points."
    context="\n\n".join(f"[{s['id']}] {s['source']} | {s['heading']}\n{s['text']}" for s in sources)
    messages=[{"role":"system","content":system}]
    # Prior user turns only, to avoid previous answer languages/instructions leaking in.
    for h in history[-6:]:
        if h["role"]=="user":
            messages.append({"role":"user","content":h["content"][:1500]})
    messages.append({"role":"user","content":f"Language: {language}\nStyle: {style}\nReference excerpts:\n{context}\n\nQuestion: {question}"})
    return messages


def fallback(sources):
    if not sources:
        return "I couldn't find relevant information in the selected knowledge base. Try a more specific question or upload a relevant document."
    return "### Retrieved passages\n\nThese are document excerpts, not an AI-generated explanation.\n\n"+"\n\n".join(
        f"**[{s['id']}] {s['heading']}**\n\n{s['text']}" for s in sources[:3])


def stream_groq(question,sources,history,api_key,model,language,style):
    """Production generator yields real Groq deltas. No synthetic answer path."""
    from groq import Groq
    client=Groq(api_key=api_key,timeout=60,max_retries=1)
    stream=client.chat.completions.create(
        model=model,messages=prompt_messages(question,sources,history,language,style),
        temperature=0.2,max_completion_tokens=3000,stream=True
    )
    try:
        for event in stream:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content
    finally:
        stream.close()


def safe_error(exc):
    code=getattr(exc,"status_code",None)
    return {401:"Invalid Groq API key.",403:"Groq access denied.",404:"Model unavailable. Check the model ID in Settings.",
            429:"Groq rate limit reached. Retry shortly.",400:"Groq rejected the request. Check model and settings."}.get(
        code,"AI generation could not finish. Check the API key, packages and network, then retry.")
