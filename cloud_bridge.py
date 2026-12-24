"""Narrow in-process transport for the premium Streamlit custom component.

Requests are dispatched to the existing FastAPI ASGI app through TestClient,
never to a browser-visible localhost port or an arbitrary remote URL.
"""
import base64
import binascii
import re
from urllib.parse import urlsplit, parse_qs

from fastapi.testclient import TestClient

ID = r"[a-f0-9]{32}"
OWNER_RE = re.compile(r"^"+ID+r"$")
MAX_UPLOAD = 8 * 1024 * 1024
ROUTES = [
    ("GET", re.compile(r"^/api/state$")),
    ("GET", re.compile(r"^/api/chats$")),
    ("POST", re.compile(r"^/api/chats$")),
    ("GET", re.compile(r"^/api/chats/"+ID+r"$")),
    ("PATCH", re.compile(r"^/api/chats/"+ID+r"$")),
    ("DELETE", re.compile(r"^/api/chats/"+ID+r"$")),
    ("POST", re.compile(r"^/api/chats/"+ID+r"/stop$")),
    ("POST", re.compile(r"^/api/chats/"+ID+r"/generate$")),
    ("GET", re.compile(r"^/api/chats/"+ID+r"/progress/"+ID+r"$")),
    ("POST", re.compile(r"^/api/library$")),
    ("POST", re.compile(r"^/api/library/reset$")),
]


def error(request_id, status, message):
    return {"id":request_id,"status":status,"body":{"detail":message}}


def dispatch(asgi_app, event, owner, server_api_key="", default_model=""):
    """Validate a bounded component request and return JSON to the component."""
    if not isinstance(event,dict):
        return error("",400,"Invalid component request.")
    request_id=str(event.get("id",""))[:100]
    if not isinstance(owner,str) or not OWNER_RE.fullmatch(owner):
        return error(request_id,403,"Invalid browser session.")
    method=str(event.get("method","GET")).upper()
    path=str(event.get("path",""))
    if len(path)>500:
        return error(request_id,400,"Invalid request path.")
    try:
        parts=urlsplit(path)
    except ValueError:
        return error(request_id,400,"Invalid request path.")
    if parts.scheme or parts.netloc or parts.fragment or not any(
        m==method and pattern.fullmatch(parts.path) for m,pattern in ROUTES
    ):
        return error(request_id,403,"Operation is not available.")
    params=parse_qs(parts.query)
    if parts.path=="/api/state":
        mode=params.get("mode",["fast"])[0]
        if mode not in ("fast","hybrid"):
            return error(request_id,400,"Invalid retrieval mode.")
        path=parts.path+"?mode="+mode
    elif parts.path.endswith("/generate"):
        # Prevent a blocking in-process HTTP stream. Poll persisted deltas instead.
        path=parts.path+"?poll=true"
    elif params:
        return error(request_id,400,"Unexpected query parameters.")
    else:
        path=parts.path
    body=event.get("body")
    if body is not None and not isinstance(body,dict):
        return error(request_id,400,"Invalid JSON body.")
    if parts.path.endswith("/generate"):
        body=dict(body or {})
        if not body.get("api_key") and server_api_key:
            body["api_key"]=server_api_key
        if not body.get("model") and default_model:
            body["model"]=default_model
    files=None
    if parts.path=="/api/library":
        uploaded=event.get("files")
        if not isinstance(uploaded,list) or not 1<=len(uploaded)<=50:
            return error(request_id,400,"Select one or more documents.")
        total=0
        files=[]
        for item in uploaded:
            if not isinstance(item,dict):
                return error(request_id,400,"Invalid document.")
            encoded=item.get("data","")
            if not isinstance(encoded,str) or len(encoded)>MAX_UPLOAD*4//3+8:
                return error(request_id,413,"Cloud uploads are limited to 8 MB total.")
            try:
                data=base64.b64decode(encoded,validate=True)
            except (ValueError, binascii.Error):
                return error(request_id,400,"Invalid file data.")
            total+=len(data)
            if total>MAX_UPLOAD:
                return error(request_id,413,"Cloud uploads are limited to 8 MB total.")
            name=str(item.get("name","document.txt"))[:200]
            mime=str(item.get("type","application/octet-stream"))[:100]
            files.append(("files",(name,data,mime)))
    try:
        with TestClient(asgi_app,raise_server_exceptions=False) as client:
            client.cookies.set("dsgpt_session",owner)
            if files is not None:
                response=client.request(method,path,files=files)
            elif body is not None and method not in ("GET","HEAD"):
                response=client.request(method,path,json=body)
            else:
                response=client.request(method,path)
            try:
                result=response.json()
            except ValueError:
                return error(request_id,response.status_code if response.status_code>=400 else 500,
                             "The workspace could not complete the request.")
            if parts.path=="/api/state" and isinstance(result,dict):
                result["server_key"]=bool(server_api_key or result.get("server_key"))
                if default_model:result["default_model"]=default_model
            return {"id":request_id,"status":response.status_code,"body":result}
    except Exception:
        return error(request_id,500,"The workspace could not complete the request. Retry.")
