"""SQLite chat persistence, scoped to a random browser session."""
from contextlib import contextmanager
import json
import sqlite3
import time
import uuid
from pathlib import Path


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL,
                updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                status TEXT NOT NULL, sources TEXT NOT NULL, error TEXT NOT NULL DEFAULT '',
                UNIQUE(chat_id,seq)
            );
            CREATE INDEX IF NOT EXISTS owner_chats ON chats(owner, updated);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=12)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _chat(db, owner, cid):
        row = db.execute("SELECT * FROM chats WHERE owner=? AND id=?", (owner,cid)).fetchone()
        if row is None:
            raise KeyError("Conversation not found.")
        return row

    def list(self, owner):
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT id,title,updated FROM chats WHERE owner=? ORDER BY updated DESC", (owner,))]

    def new(self, owner, title="New conversation"):
        cid = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO chats VALUES (?,?,?,?)",(cid,owner,title,time.time()))
        return cid

    def get(self, owner, cid):
        with self.connect() as db:
            result = dict(self._chat(db,owner,cid))
            result["messages"] = []
            for row in db.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY seq",(cid,)):
                msg = dict(row)
                msg["sources"] = json.loads(msg["sources"])
                result["messages"].append(msg)
            return result

    def rename(self, owner, cid, title):
        with self.connect() as db:
            self._chat(db,owner,cid)
            db.execute("UPDATE chats SET title=?,updated=? WHERE id=?",(title,time.time(),cid))

    def delete(self, owner, cid):
        with self.connect() as db:
            self._chat(db,owner,cid)
            db.execute("DELETE FROM chats WHERE id=?",(cid,))

    def start(self, owner, cid, question=None, edit_id=None, regenerate_id=None):
        """Atomically start a turn; edit/regenerate truncate descendants."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            chat = self._chat(db,owner,cid)
            rows = [dict(r) for r in db.execute(
                "SELECT * FROM messages WHERE chat_id=? ORDER BY seq",(cid,))]
            if any(r["status"] == "generating" for r in rows):
                raise ValueError("A response is already generating.")
            if edit_id:
                row = next((r for r in rows if r["id"]==edit_id and r["role"]=="user"),None)
                if row is None:
                    raise ValueError("Message is not editable.")
                db.execute("DELETE FROM messages WHERE chat_id=? AND seq>=?",(cid,row["seq"]))
                rows = [r for r in rows if r["seq"]<row["seq"]]
            elif regenerate_id:
                row = next((r for r in rows if r["id"]==regenerate_id and r["role"]=="assistant"),None)
                if row is None:
                    raise ValueError("Message is not regeneratable.")
                users = [r for r in rows if r["role"]=="user" and r["seq"]<row["seq"]]
                if not users:
                    raise ValueError("No question found.")
                question = users[-1]["content"]
                db.execute("DELETE FROM messages WHERE chat_id=? AND seq>=?",(cid,row["seq"]))
                rows = [r for r in rows if r["seq"]<row["seq"]]
                if not rows or rows[-1]["role"]!="user":
                    raise ValueError("Invalid conversation order.")
            if not question or not question.strip():
                raise ValueError("Enter a question.")
            if len(question)>4000:
                raise ValueError("Question is too long.")
            if not regenerate_id:
                seq = rows[-1]["seq"]+1 if rows else 0
                user = {"id":uuid.uuid4().hex,"chat_id":cid,"seq":seq,"role":"user",
                        "content":question.strip(),"status":"complete","sources":"[]","error":""}
                db.execute("INSERT INTO messages VALUES (:id,:chat_id,:seq,:role,:content,:status,:sources,:error)",user)
                rows.append(user)
            assistant = {"id":uuid.uuid4().hex,"chat_id":cid,"seq":rows[-1]["seq"]+1,
                         "role":"assistant","content":"","status":"generating","sources":"[]","error":""}
            db.execute("INSERT INTO messages VALUES (:id,:chat_id,:seq,:role,:content,:status,:sources,:error)",assistant)
            title = chat["title"]
            if title=="New conversation":
                title = " ".join(question.split())[:64]
            db.execute("UPDATE chats SET title=?,updated=? WHERE id=?",(title,time.time(),cid))
            return assistant["id"], question, rows[:-1]

    def save_response(self, owner, cid, mid, content, status, sources, error=""):
        with self.connect() as db:
            self._chat(db,owner,cid)
            db.execute("UPDATE messages SET content=?,status=?,sources=?,error=? WHERE id=? AND chat_id=?",
                       (content,status,json.dumps(sources,ensure_ascii=False),error,mid,cid))
            db.execute("UPDATE chats SET updated=? WHERE id=?",(time.time(),cid))

    def recover(self):
        """After a server restart, leave interrupted messages available for retry."""
        with self.connect() as db:
            db.execute("UPDATE messages SET status='stopped',error='Server restarted during generation.' WHERE status='generating'")
