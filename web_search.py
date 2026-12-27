"""Explicit opt-in, one bounded Tavily web search per user question."""
from urllib.parse import urlsplit
import re
import httpx

ENDPOINT = "https://api.tavily.com/search"


def documentation_domains(question):
    """For known library/API questions, prefer the official documentation."""
    if not re.search(r"\b(code|api|import|function|method|implement(?:ation)?|runnable|error|docs?|documentation|version)\b", question, re.I):
        return []
    domains = []
    for pattern, official in (
        (r"\blang(graph|chain)\b", ["docs.langchain.com", "reference.langchain.com"]),
        (r"\bgroq\b", ["console.groq.com"]),
        (r"\bfaiss\b", ["faiss.ai"]),
        (r"\bstreamlit\b", ["docs.streamlit.io"]),
        (r"\bscikit.learn\b|\bsklearn\b", ["scikit-learn.org"]),
        (r"\bpandas\b", ["pandas.pydata.org"]),
        (r"\bnumpy\b", ["numpy.org"]),
        (r"\bhugging.face\b|\btransformers\b", ["huggingface.co"]),
    ):
        if re.search(pattern, question, re.I):
            domains.extend(official)
    return list(dict.fromkeys(domains))


def search_web(question, key, *, client=None):
    """Return snippets only; never fetch arbitrary URLs or send document contents."""
    if not key.strip():
        raise ValueError("Tavily key is not configured.")
    own = client is None
    client = client or httpx.Client(timeout=12, follow_redirects=False)
    try:
        payload = {"query": question[:4000], "search_depth": "basic",
                   "max_results": 3, "include_answer": False,
                   "include_raw_content": False, "auto_parameters": False}
        domains = documentation_domains(question)
        if domains:
            payload["include_domains"] = domains
        response = client.post(ENDPOINT,
            headers={"Authorization": "Bearer " + key}, json=payload)
        response.raise_for_status()
        data = response.json()
        results = []
        seen = set()
        for item in data.get("results", [])[:3]:
            url = str(item.get("url", ""))[:1500]
            parts = urlsplit(url)
            if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password or url in seen:
                continue
            snippet = str(item.get("content") or "").strip()[:1100]
            if not snippet:
                continue
            seen.add(url)
            results.append({"source": url, "url": url, "heading": str(item.get("title") or parts.hostname)[:200],
                            "text": snippet, "kind": "web"})
        return results
    finally:
        if own:
            client.close()
