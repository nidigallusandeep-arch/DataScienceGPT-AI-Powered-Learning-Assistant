# DataScienceGPT — Premium learning workspace

A local, single-user AI learning application with a responsive browser-native chat interface and a retained Streamlit entry point. It uses the original roadmap and original Python RAG code (FAISS, Hugging Face/MiniLM, BM25, Groq). No generated mock conversations are included in the app.

## Start here (macOS / VS Code)

Extract the ZIP and open **DataScienceGPT_Premium** as a folder in VS Code. Stop any previous Streamlit server with Ctrl+C.

```bash
python3 -m venv myenv
source myenv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

Open **http://127.0.0.1:8501** in your browser. If that port is in use, run `python run.py --port 8502`.

Use your existing Groq key: copy your old project's **.env** into this folder, or run `cp .env.example .env` and open/edit it:

```dotenv
GROQ_API_KEY=your_actual_key
GROQ_MODEL=openai/gpt-oss-20b
```

You can instead enter a key and change the model in Settings. A key entered there remains in memory for the current page and is not stored in browser local storage or chat history. A server-side key can also be read from an existing, valid `.streamlit/secrets.toml`. Never commit a key.

The built-in dataset is already included. Ask a question to index it automatically. No key? The app explicitly displays actual retrieved passages (not a generated AI response). A valid key is required for live Groq-generated answers.

### Streamlit options

- For the best full-screen responsive interface, use **python run.py**. FastAPI serves the frontend and actual streaming endpoint.
- To keep using Streamlit locally, run `python -m streamlit run app.py`. It starts a local companion server on port 8765 and embeds the premium workspace. A full-screen link is also provided.
- The original working Streamlit implementation is included, unchanged, as `streamlit_legacy.py`. Run `python -m streamlit run streamlit_legacy.py` if you want the old native Streamlit controls.

The embedded launcher is for local use, not Streamlit Community Cloud. For remote deployment, deploy the FastAPI service directly behind HTTPS with access controls.

## Features

- Distinct dark teal / light workspace, responsive layout, sidebar collapse and mobile drawer.
- 13 interactive learning topics, actual message input.
- True Groq delta streaming, animated typing, immediate local Stop, regenerate, edit and resend, copy response and code.
- Markdown via locally bundled Marked lexer; DOM-based rendering (no untrusted HTML injection), code highlighting and reference expansion.
- Actual SQLite conversation history, rename, search, delete, session-specific retrieval and conversation refresh across tabs.
- Settings for model, language, answer depth, retrieval mode and number of passages.
- Built-in archive or multiple PDF/Markdown/TXT/DOCX/Python files (or one ZIP). Real source filenames and page numbers from PDF extraction.
- No-match messages, actionable API errors, honest local excerpts if AI is unavailable.

## Architecture

```text
DataScienceGPT_Premium/
├── run.py                  Full-screen local web server
├── app.py                  Optional Streamlit launcher
├── streamlit_legacy.py     Preserved V2 Streamlit frontend
├── server.py               API, streaming, cancellation, session routing
├── store.py                SQLite history and turn mutations
├── knowledge.py            Adapter, indexing, retrieval, Groq streaming
├── rag_core.py             Original V2 RAG core (unchanged)
├── static/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── vendor/             Locally bundled Marked & license
├── data/                   Original roadmap ZIP
├── tests/
├── .streamlit/config.toml
├── .env.example
├── requirements.txt
└── requirements-dev.txt
```

### Retrieval and source handling

Original zipped roadmap → original document readers → original heading-aware chunking → BM25 + optional embedding vectors → original hybrid retrieval → reference passages with IDs → Groq stream → rendered answer and references.

The original project's FAISS index lived in process memory, so the premium app rebuilds it using the same original code rather than copying nonexistent serialized files. Fast mode is the initial setting to avoid first-run model download latency. Select Hybrid mode in Settings for Hugging Face/FAISS; on failure BM25 continues working. The source path suffix is parsed for the true one-based page number when a PDF was loaded. Markdown files have no PDF page number.

### Conversation semantics

SQLite is stored in `runtime/chats.sqlite3`; per-browser random session cookie scopes access, so reopening the same browser retains history. A new browser or cleared cookies starts a new session. Open conversations synchronize by polling the server every 2.5 seconds when not streaming. Editing a previous user message or regenerating an earlier answer replaces the subsequent branch (the UI asks before regenerating an earlier answer). Stop saves the partial response immediately and discards subsequent deltas; the upstream Groq connection may take until its next token/read timeout to close. An interrupted server marks unfinished responses as stopped on restart.

Uploaded sources replace the active knowledge base for that browser session and persist under runtime/uploads; old conversations retain their original reference excerpts. Restore built-in dataset from Settings.

### Testing

Run the original RAG smoke test and integration/renderer checks:

```bash
python -m pip install -r requirements-dev.txt
PYTHONPATH=. python tests/test_original_rag.py
PYTHONPATH=. python tests/test_api.py
PYTHONPATH=. python tests/test_language.py
node tests/test_renderer.cjs
```

The API test uses the actual roadmap, real PDF extraction, and a test-only deterministic streaming provider to validate transport and cancellation without a paid API key. It never runs in the application. The JS renderer test checks real Marked output with a minimal DOM harness. The browser test is also provided; with Playwright's Chromium installed, run `python tests/browser_fixture.py` in one terminal and `python tests/test_browser.py` in another. It is designed for localhost-only test data. The actual browser test could not execute in the build workspace because Chromium's executable was absent.

### Deployment boundary

This is a polished local application, not an audited multi-tenant cloud product. It binds to loopback by default. Before multi-user internet deployment, add authentication/authorization, encrypted HTTPS transport, rate limits, resource quota and retention policy, monitoring, backup and production security review. Keep only one app worker in the provided local configuration; the generation job registry is process-local. Live Groq and real FAISS/Hugging Face integration need a valid account/network and installed packages; the automated tests used a controlled provider and lightweight embedding fixture for those paths.

Only relevant selected reference passages, question and conversational context are sent to Groq; do not upload confidential material without permission. Scanned/image-only PDF files require OCR before upload.

### Source provenance

The original roadmap archive and V2 `rag_core.py` are retained byte-for-byte. The available original project was inspected in the shared workspace; later local Mac edits were not accessible, so those are not silently overwritten. Existing keys can be reused from your own local environment.
