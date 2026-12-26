# DataScienceGPT retrieval quality update

This patch overlays the existing DataScienceGPT_Fix project. It does not replace app.py, cloud_ui, static, store.py, the original roadmap ZIP, conversation database, requirements or secrets.

## Changes

- Improved BM25 retrieval: query normalization, short technical acronym aliases, conservative typo correction, heading/coverage-based reranking, reduced roadmap/reference-page noise, duplicate filtering. The number of returned passages can be below the selected maximum.
- Hybrid mode uses the existing embedding model/FAISS (or its existing NumPy fallback) and filtered BM25 candidates; semantic-only retrieval is gated by a conservative cosine threshold. It still needs the actual model download and adequate resources. Fast mode works without downloading embeddings.
- Built-in roadmap automatically includes the new Markdown lesson on Python for ML and generative AI. The original ZIP is unchanged. User-uploaded documents are never mixed with the added lesson.
- Updated answer prompt distinguishes cited knowledge-base content from uncited general background. Completed message source panels show only retrieved excerpts actually cited in the answer. This is attribution filtering, not a guarantee of answer correctness or full factual validation.
- No new API keys or packages are required.

## Install on macOS

Download and extract the update archive. From Terminal:

```bash
cd ~/Downloads/DataScienceGPT_Fix
git status
ditto ~/Downloads/DataScienceGPT_RAG_Update .
git add rag_core.py knowledge.py server.py roadmap_additions tests/test_retrieval_quality.py RAG_UPDATE.md
git diff --cached --stat
git commit -m "Improve RAG retrieval and source relevance"
git push origin main
```

If the extracted directory is in another location, change the source path. Do not copy your .env or secrets into Git. Existing uncommitted edits to those three .py files should be backed up first.

Streamlit Cloud should redeploy the repository update; reboot if necessary. Keep the app entrypoint app.py. Existing old chat messages are not rewritten; use a new chat or regenerate an old answer. Under Knowledge Base choose the built-in roadmap to use the added lesson. Fast mode is the lightest cloud option; Hybrid requires model initialization. The existing API secret remains in Streamlit settings.

Test queries:
- Why Python is the go-to language for machine learning and generative AI?
- What is Python?
- What is Pyhon?
- What is RAG?
- Difference between KNN and SVM

## Tests

```bash
PYTHONPATH=. python tests/test_retrieval_quality.py
```

Tested against the original bundled roadmap and existing backend with a deterministic test-only response stream and test-only embedding model. The actual Groq service, real Hugging Face model download and deployed browser were not tested in this workspace. The relevance rules are heuristic; different queries and languages still require evaluation. No production dummy answers are used.
