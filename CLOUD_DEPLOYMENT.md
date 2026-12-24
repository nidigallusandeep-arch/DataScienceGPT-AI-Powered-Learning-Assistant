# DataScienceGPT — Premium Streamlit Community Cloud update

This is an **overlay update** for the existing DataScienceGPT_Premium repository.
It retains the original premium teal/light/dark workspace, original static assets,
original roadmap dataset, original RAG core and original knowledge adapter.

## Update your existing project

Extract this archive in Downloads. Merge its contents into your existing folder
(the original project must already contain `data/`, `static/`,
`knowledge.py`, `rag_core.py`, and `store.py`).

On macOS:

```bash
ditto ~/Downloads/DataScienceGPT_Cloud_Update ~/Downloads/DataScienceGPT_Premium
cd ~/Downloads/DataScienceGPT_Premium
git add app.py server.py cloud_bridge.py cloud_ui requirements.txt tests/test_cloud_bridge.py tests/test_cloud_frontend.cjs CLOUD_DEPLOYMENT.md
git commit -m "Deploy premium workspace on Streamlit Cloud"
git push origin main
```

Your existing `.env`, dataset, local `run.py` and original `static/` directory are untouched.
The update replaces `app.py`, `server.py`, and `requirements.txt`, adding the custom
component frontend and transport. Back up any local changes to these three files
before merging.

## Streamlit Cloud

1. In Streamlit Community Cloud, choose your existing GitHub repo and branch main.
2. Choose main file path **app.py**. The updated entrypoint uses the local
   bundled component, not a localhost iframe or subprocess.
3. In app settings / advanced settings, configure:
   ```toml
   GROQ_API_KEY = "your_actual_key"
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
   A server key is optional. A public demo can require each visitor to provide their
   own API key; if providing your own key, restrict access and usage appropriately.
4. Reboot the existing app or deploy if it is new.

Never commit the key or `.env`, `.streamlit/secrets.toml`, `runtime/` or `myenv/`.
The program reads server-side secrets without placing them in component arguments.

## Optional local test

```bash
source myenv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8503
```

The standalone local FastAPI mode also remains available using the original
`python run.py` command (use a different port from Streamlit).

## Technical approach

- The original interface is served as a bundled Streamlit custom component.
- The browser's API calls are serialized over the Streamlit component lifecycle.
- Python dispatches allowed operations to the same FastAPI app **in process**.
  No browser-accessible localhost service, tunnel or extra port is needed.
- Groq generation still runs on the original server worker. The embedded
  component polls real persisted partial responses during generation (about
  0.6-second polling plus Streamlit rerun time), delivering progressively rendered
  text rather than an independent HTTP token-by-token stream.
- Stop, edit, regenerate, rename, delete, conversation search, restore/upload,
  language selection, theme toggle, and citation rendering reuse the original UI
  and backend. Multipart uploads are translated to the bridge, capped at 8 MB.
- History uses the same SQLite model with a random browser workspace ID. Browser
  local storage retains the ID when supported, but Streamlit Cloud disk is not
  guaranteed durable across instance replacements or restarts. This is not a
  multi-user authenticated cloud service.

## Build checks

PASS — Python/JS syntax; original standalone API tests; original roadmap
retrieval; Cloud bridge routes and ownership; incremental polling; stop; rename,
delete, upload/reset; frontend transport handshake and streamed delta
reconstruction using a simulated parent.

Not run — actual Streamlit runtime or live Community Cloud interface because
Streamlit and a browser executable were unavailable in the build environment.
The Groq transport test uses a test-only provider; the production code calls
the actual API. Browser-level appearance, clipboard permissions in component
iframes, real Groq key/model, and cloud resource capacity need deployment
verification. Choose Fast Search initially; Hybrid downloads embeddings and
may exceed available cloud resources. The existing source files and citations
remain intact.

## If deployment fails

Check Manage app → logs and verify all four new entries were pushed:
app.py, cloud_bridge.py, cloud_ui/ and server.py. Ensure requirements.txt
contains httpx, and do not point to streamlit_legacy.py or run.py.
