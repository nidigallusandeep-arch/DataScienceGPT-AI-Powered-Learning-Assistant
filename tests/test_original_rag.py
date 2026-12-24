"""Smoke test using the actual bundled archive and a lightweight fake embedder."""
import re
from pathlib import Path
import numpy as np
from rag_core import read_zip, make_chunks, build_index, retrieve


class TestEmbedder:
    def encode(self, texts, **kwargs):
        words = ["python", "rag", "machine", "learning", "sql", "definition", "transformer"]
        return np.array([[len(re.findall(r"\b" + word + r"\b", text.lower()))
                          for word in words] for text in texts], dtype=np.float32)


if __name__ == "__main__":
    archive = next((Path(__file__).resolve().parents[1] / "data").glob("*.zip"))
    docs, warnings = read_zip(archive.read_bytes())
    chunks = make_chunks(docs)
    assert len(docs) > 100
    assert len(chunks) > 500
    assert not warnings, warnings
    assert any(c.heading.endswith("Python") and "Definition:" in c.text for c in chunks)
    index = build_index(chunks, TestEmbedder())
    results = retrieve("What is Python?", chunks, index, TestEmbedder(), 6)
    assert len(results) == 6
    assert any("Python" in item["heading"] or "Python" in item["text"] for item in results)
    assert all(item["source"] and item["text"] for item in results)
    print(f"PASS: {len(docs)} documents, {len(chunks)} chunks, retrieval via {index['engine']}")

    from rag_core import build_keyword_index, keyword_retrieve, hybrid_retrieve
    keyword_index = build_keyword_index(chunks)
    keyword = keyword_retrieve("What is Python?", chunks, keyword_index, 6)
    assert keyword
    assert "python" in keyword[0]["heading"].lower() or "python" in keyword[0]["text"].lower()
    assert keyword_retrieve("zzxxnotpresentzzxx", chunks, keyword_index) == []
    combined = hybrid_retrieve("What is RAG?", chunks, index, keyword_index, TestEmbedder(), 6)
    assert len(combined) == 6
    offline = hybrid_retrieve("What is RAG?", chunks, None, keyword_index, None, 6)
    assert len(offline) == 6
    print("PASS: offline BM25 search, hybrid search, no-match handling")
