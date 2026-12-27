"""Session-local backend for the Streamlit premium frontend.

Each answer runs in one background thread. The frontend polls real provider
deltas rather than blocking a Streamlit rerun or simulating text.
"""
import base64
import copy
import re
import threading
import time
import uuid
from functools import lru_cache
from pathlib import PurePosixPath
from urllib.parse import urlsplit, parse_qs

from assistant import (
    DEFAULT_MODEL, MAX_QUESTION, LANGUAGES, STYLES, load_roadmap,
    load_uploads, stream_answer, finish_answer, safe_error, review_answer,
    curated_example, fit_sources, normalize_answer, adaptive_retrieve,
    reference_code_section, IncompleteGenerationError, is_code_request,
    MAX_CONTEXT, MAX_REFERENCE_CONTEXT,
)

from quality import code_notice, answer_issues, explanation_only
from web_search import search_web

ID = re.compile(r"[a-f0-9]{32}")
CHAT_PATH = re.compile(r"/api/chats/([a-f0-9]{32})(?:/(generate|stop|progress/([a-f0-9]{32})))?")
BUDGETS = {1200, 2400, 3000, 4000, 6000}
MAX_UPLOAD = 8 * 1024 * 1024


@lru_cache(maxsize=2)
def roadmap(semantic=False):
    return load_roadmap(semantic)


def uid():
    return uuid.uuid4().hex


def message(role, content="", status="done"):
    return {"id": uid(), "role": role, "content": content, "status": status,
            "sources": [], "error": "", "phase": "Preparing answer…"}


def display_sources(rows):
    return [dict(row, name=row["heading"] if row.get("kind") == "web" else PurePosixPath(row["source"]).name) for row in rows]


class Workspace:
    def __init__(self, generator=None, roadmap_loader=None, reviewer=None, web_searcher=None):
        self.lock = threading.RLock()
        self.chats = {}
        self.jobs = {}
        self.uploaded = None
        self.upload_items = None
        self.upload_semantic = False
        self.generator = generator or stream_answer
        self.reviewer = reviewer or review_answer
        self.web_searcher = web_searcher or search_web
        self.roadmap_loader = roadmap_loader or roadmap

    def _kb(self, mode):
        semantic = mode == "hybrid"
        if self.upload_items is not None:
            if self.uploaded is None or self.upload_semantic != semantic:
                self.uploaded = load_uploads(self.upload_items, semantic)
                self.upload_semantic = semantic
            return self.uploaded
        return self.roadmap_loader(semantic)

    def knowledge(self, mode="fast"):
        # Initial display should not trigger a long semantic model download.
        try:
            kb = self.uploaded if self.upload_items is not None else self.roadmap_loader(False)
            if kb is None:
                raise ValueError("Index unavailable")
            return {"ready": True, "dataset": "Uploaded documents" if self.upload_items is not None else "Data Science & Gen AI roadmap",
                    "documents": kb.documents, "chunks": len(kb.chunks), "engine": kb.engine,
                    "warnings": kb.warnings}
        except Exception:
            return {"ready": False, "dataset": "General AI mode", "documents": 0, "chunks": 0,
                    "engine": "General AI · no index"}

    def _find(self, cid, mid):
        return next(m for m in self.chats[cid]["messages"] if m["id"] == mid)

    def _list(self):
        return [{"id": c["id"], "title": c["title"]} for c in
                sorted(self.chats.values(), key=lambda c: c["updated"], reverse=True)]

    def _work(self, cid, mid, question, settings, key, stop, web_key=""):
        answer = ""
        rows = []
        stream = None
        err = ""
        final_status = "done"
        notice = ""
        reference = ""
        try:
            with self.lock:
                self._find(cid, mid)["phase"] = "Searching your knowledge base…"
            try:
                # The index is immutable while an answer is running.
                kb = self._kb(settings["mode"])
                rows = adaptive_retrieve(kb, question, settings["top_k"])
                engine = kb.engine
                notice = " ".join(kb.warnings[:1])
            except Exception:
                rows = []
                engine = "General AI"
                notice = "Knowledge retrieval unavailable; using general AI knowledge."
            if stop.is_set():
                return
            # The bundled source file is available for matching code requests only.
            # Private uploaded collections remain isolated from bundled examples.
            example = curated_example(question) if self.upload_items is None else None
            if example:
                rows = [example] + rows
            if settings.get("web", False):
                if not web_key:
                    notice += " Live web search was enabled, but TAVILY_API_KEY is missing. Using available knowledge."
                else:
                    with self.lock:
                        self._find(cid, mid)["phase"] = "Searching the web…"
                    try:
                        web_rows = self.web_searcher(question, web_key)
                        if web_rows:
                            # Keep complete reference example first and reserve room
                            # for web snippets before less relevant roadmap excerpts.
                            rows = ([example] if example else []) + web_rows + ([r for r in rows if r is not example])
                            notice += " Live web snippets retrieved; verify original linked pages."
                        else:
                            notice += " Web search returned no usable snippets."
                    except Exception:
                        notice += " Live web search unavailable; using available knowledge."
            rows = fit_sources(rows, MAX_REFERENCE_CONTEXT if example and any(r.get("kind") == "web" for r in rows) else MAX_CONTEXT)
            # The curated file must fit completely; never display a clipped program.
            example_row = next((r for r in rows if r.get("kind") == "example"), None)
            if example_row and example and example_row["text"] == example["text"]:
                reference = reference_code_section(example_row, settings["language"])
            if stop.is_set():
                return
            with self.lock:
                self._find(cid, mid).update(phase="Generating live answer…",
                                            engine=engine, notice=notice, content=reference)
            def preview(text):
                if reference:
                    text = explanation_only(normalize_answer(text))
                    return reference + ("\n\n---\n\n" + text if text else "")
                return text

            # A normal request streams immediately. The matching reference route
            # shows the exact project example alongside a real model explanation.
            budget = min(settings["budget"], 1200) if reference else settings["budget"]
            truncated = False
            try:
                stream = self.generator(question, rows, key, settings["model"],
                                        settings["language"], settings["style"], budget)
                for delta in stream:
                    if stop.is_set():
                        break
                    answer += delta
                    with self.lock:
                        self._find(cid, mid)["content"] = preview(answer)
            except IncompleteGenerationError as exc:
                truncated = True
                err = safe_error(exc)
                final_status = "error"
            if stop.is_set():
                final_status = "stopped"
            else:
                # One bounded correction request. Live mode attempts repair only
                # for truncated responses or serious warnings on requested code;
                # Smart repair covers any detected static warning, Reviewed always.
                issues = answer_issues(normalize_answer(answer))
                needs_review = (truncated or settings["quality"] == "reviewed" or
                                (issues and (settings["quality"] == "repair" or
                                             (is_code_request(question) and not reference))))
                if answer.strip() and needs_review:
                    draft = answer
                    if stream is not None:
                        stream.close()
                        stream = None
                    try:
                        with self.lock:
                            self._find(cid, mid).update(
                                phase="Recovering incomplete answer…" if truncated else
                                "Reviewing and improving the draft…", content=preview(""))
                        reviewed = ""
                        stream = self.reviewer(question, rows, key, settings["model"],
                                               settings["language"], settings["style"],
                                               budget, draft)
                        for delta in stream:
                            if stop.is_set():
                                break
                            reviewed += delta
                            with self.lock:
                                self._find(cid, mid)["content"] = preview(reviewed)
                        if stop.is_set():
                            answer = draft
                            notice += " Review stopped; showing the initial unreviewed draft."
                        elif not reviewed.strip():
                            answer = draft
                            notice += " Review returned no answer; showing the initial unreviewed draft."
                        else:
                            new_issues = answer_issues(normalize_answer(reviewed))
                            initial_issues = answer_issues(normalize_answer(draft))
                            if (len(new_issues) > len(initial_issues) or
                                    (truncated and new_issues)):
                                answer = draft
                                notice += " Review did not resolve static code warnings; retained the initial answer."
                            else:
                                answer = reviewed
                                # A successful compact replacement is not a proof
                                # of runtime correctness; existing warnings remain.
                                final_status, err = "done", ""
                                notice += (" Incomplete answer replaced by a shorter model-reviewed answer."
                                           if truncated else " Model-reviewed answer (not independently verified).")
                    except Exception as exc:
                        answer = draft
                        notice += " Review unavailable; showing the initial unreviewed answer. " + safe_error(exc)
        except Exception as exc:
            if stop.is_set():
                final_status = "stopped"
            else:
                final_status = "error"
                err = safe_error(exc)
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            if stop.is_set():
                final_status = "stopped"
                err = ""
            if reference:
                prose = explanation_only(normalize_answer(answer))
                answer = reference + ("\n\n---\n\n" + prose if prose else "")
                notice += " Project reference code is shown verbatim; any accompanying explanation is generated live. Code was not executed in chat."
            if answer.strip():
                answer, cited = finish_answer(answer, rows, settings["language"])
            else:
                answer, cited = "", []
            diagnostic = code_notice(answer) if answer else ""
            with self.lock:
                m = self._find(cid, mid)
                m.update(content=answer, sources=display_sources(cited), status=final_status,
                         error=err, notice=" ".join(x.strip() for x in (notice, diagnostic) if x.strip()))
                self.jobs.pop(cid, None)

    def _start(self, cid, body, server_key, default_model, web_key=""):
        if self.jobs:
            raise ValueError("Stop or finish the current response first.")
        key = str(body.get("api_key") or server_key).strip()
        if not key:
            raise ValueError("Add your Groq API key in Settings before asking a question.")
        if len(key) > 500:
            raise ValueError("Invalid API key.")
        model = str(body.get("model") or default_model or DEFAULT_MODEL).strip()[:200]
        language = body.get("language", "English")
        style = body.get("style", "Detailed explanation")
        mode = body.get("mode", "fast")
        if language not in LANGUAGES or style not in STYLES or mode not in {"fast", "hybrid"}:
            raise ValueError("Invalid response settings.")
        quality = body.get("quality", "live")
        if quality not in {"live", "reviewed", "repair"}:
            raise ValueError("Invalid answer quality mode.")
        budget = int(body.get("budget", 3000 if style == "Detailed explanation" else 1200))
        if budget not in BUDGETS:
            raise ValueError("Invalid answer token budget.")
        top_k = max(1, min(int(body.get("top_k", 3)), 5))
        question = str(body.get("question") or "").strip()
        messages = self.chats[cid]["messages"]
        target = len(messages)
        edit, regen = body.get("edit_id"), body.get("regenerate_id")
        if edit or regen:
            target = next((i for i, m in enumerate(messages) if m["id"] == (edit or regen)), -1)
            if target < 0:
                raise ValueError("Message not found.")
            if regen:
                if target == 0 or messages[target]["role"] != "assistant":
                    raise ValueError("Invalid regenerate request.")
                target -= 1
                question = messages[target]["content"]
            elif messages[target]["role"] != "user":
                raise ValueError("Invalid edit request.")
        if not question or len(question) > MAX_QUESTION:
            raise ValueError(f"Ask a question of 1–{MAX_QUESTION} characters.")
        del messages[target:]
        messages.append(message("user", question))
        m = message("assistant", status="generating")
        messages.append(m)
        if self.chats[cid]["title"] == "New conversation":
            self.chats[cid]["title"] = question[:80]
        self.chats[cid]["updated"] = time.time()
        settings = dict(model=model, language=language, style=style, mode=mode,
                        budget=budget, top_k=top_k, quality=quality, web=body.get("web") is True)
        stop = threading.Event()
        self.jobs[cid] = stop
        thread = threading.Thread(target=self._work, args=(cid, m["id"], question, settings, key, stop, web_key), daemon=True)
        thread.start()
        return {"id": m["id"]}

    def dispatch(self, event, server_key="", default_model=DEFAULT_MODEL, web_key=""):
        rid = str(event.get("id", ""))[:100]

        def reply(status, body):
            return {"id": rid, "status": status, "body": body}

        try:
            if not ID.fullmatch(rid):
                return reply(400, {"detail": "Invalid request ID."})
            parts = urlsplit(str(event.get("path", "")))
            if parts.scheme or parts.netloc or parts.fragment or len(parts.path) > 200:
                return reply(403, {"detail": "Unsupported operation."})
            path, method = parts.path, event.get("method", "GET")
            body = event.get("body") or {}
            if not isinstance(body, dict):
                raise ValueError("Invalid request body.")
            if path == "/api/state" and method == "GET":
                with self.lock:
                    chats = self._list()
                return reply(200, {"chats": chats, "server_key": bool(server_key),
                                   "default_model": default_model, "web_configured": bool(web_key),
                                   "knowledge": self.knowledge(parse_qs(parts.query).get("mode", ["fast"])[0])})
            if path == "/api/chats" and method == "POST":
                with self.lock:
                    if self.jobs:
                        raise ValueError("Stop the current answer first.")
                    if len(self.chats) >= 100:
                        raise ValueError("Delete an older chat before starting a new one.")
                    cid = uid()
                    self.chats[cid] = dict(id=cid, title="New conversation", messages=[], updated=time.time())
                    return reply(200, {"id": cid})
            if path == "/api/library" and method == "POST":
                with self.lock:
                    if self.jobs:
                        raise ValueError("Stop generation before changing documents.")
                    files = event.get("files") or []
                    if not 1 <= len(files) <= 20 or not all(isinstance(f, dict) for f in files):
                        raise ValueError("Select up to 20 supported documents.")
                    if sum(len(str(f.get("data", ""))) for f in files) > MAX_UPLOAD * 4 // 3 + 40:
                        raise ValueError("Total upload limit is 8 MB.")
                    items = [(str(f["name"])[:200], base64.b64decode(f["data"], validate=True)) for f in files]
                    if sum(len(data) for _, data in items) > MAX_UPLOAD:
                        raise ValueError("Total upload limit is 8 MB.")
                    kb = load_uploads(items)
                    self.upload_items, self.uploaded, self.upload_semantic = items, kb, False
                    return reply(200, self.knowledge())
            if path == "/api/library/reset" and method == "POST":
                with self.lock:
                    if self.jobs:
                        raise ValueError("Stop generation before changing documents.")
                    self.upload_items = self.uploaded = None
                    return reply(200, self.knowledge())
            match = CHAT_PATH.fullmatch(path)
            if not match:
                return reply(403, {"detail": "Unsupported operation."})
            cid, action, mid = match.groups()
            with self.lock:
                if cid not in self.chats:
                    return reply(404, {"detail": "Conversation not found."})
                chat = self.chats[cid]
                if action is None:
                    if method == "GET":
                        return reply(200, copy.deepcopy(chat))
                    if cid in self.jobs:
                        raise ValueError("Stop the current answer first.")
                    if method == "PATCH":
                        title = str(body.get("title", "")).strip()[:100]
                        if not title:
                            raise ValueError("Enter a conversation title.")
                        chat["title"] = title
                        return reply(200, {"ok": True})
                    if method == "DELETE":
                        del self.chats[cid]
                        return reply(200, {"ok": True})
                if action == "generate" and method == "POST":
                    return reply(200, self._start(cid, body, server_key, default_model, web_key))
                if action == "stop" and method == "POST":
                    if cid in self.jobs:
                        self.jobs[cid].set()
                    return reply(200, {"ok": True})
                if mid and method == "GET":
                    try:
                        return reply(200, copy.deepcopy(self._find(cid, mid)))
                    except StopIteration:
                        return reply(404, {"detail": "Message not found."})
            return reply(403, {"detail": "Unsupported operation."})
        except (ValueError, KeyError, TypeError) as exc:
            return reply(400, {"detail": str(exc)[:200]})
        except Exception:
            return reply(500, {"detail": "Workspace request failed. Try again."})
