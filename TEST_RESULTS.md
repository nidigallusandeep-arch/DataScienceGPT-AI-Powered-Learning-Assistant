# Build verification

Checked in the build workspace:

- PASS — Python source compilation and JavaScript syntax.
- PASS — Original dataset and RAG core SHA-256 byte identity versus the available V2 project.
- PASS — Real original corpus: 138 readable documents/pages, 1,260 chunks; BM25 and hybrid retrieval logic with a lightweight embedding fixture.
- PASS — Real local HTTP server and actual dataset lookup without an API key.
- PASS — API transport with a test-only streaming provider: deltas, cancellation, persistence/restart, conversation ownership, rename, edit, regeneration, deletion, and no-match responses.
- PASS — Multiple-document upload, extractable PDF page references, restore built-in corpus, and malformed input.
- PASS — English mismatch detection and correction retry with a test-only provider.
- PASS — Markdown renderer with real Marked lexer: headings, nested lists, tables, code, syntax styling, copy callback, sanitized HTML, safe links, and source page rendering.
- PASS — Streamlit TOML configuration parses.
- NOT RUN — Live Groq call and real Hugging Face/FAISS encode/search, because no API key and those packages/model were unavailable here.
- BLOCKED — Actual Chromium visual/browser interaction test: Playwright was present but the Chromium executable was missing. Browser test script is included. The responsive CSS and browser event wiring were implemented, and frontend rendering was tested with a minimal DOM harness.
- NOT RUN — Streamlit launcher at runtime because Streamlit was not installed in the build workspace.

All provider fixture outputs are confined to tests. The default production path calls Groq or shows explicitly labelled real document excerpts; it does not use fixture responses.
