# DataScienceGPT — AI-Powered Learning Assistant

A portable Python project for asking questions about Python, SQL, data science, statistics, machine learning, deep learning, NLP, LLMs, RAG, GenAI, MLOps and interview preparation. Questions outside the roadmap are also sent to Groq, rather than being rejected just because retrieval found nothing.

## What's included

- `DataScienceGPT.ipynb`: complete Jupyter/VS Code notebook with a live question loop
- `app.py`: full-screen green workspace using a native bidirectional Streamlit component
- `native_app.py`: simpler Streamlit fallback interface
- `workspace.py`: session-isolated chat state and background answer streaming
- `cloud_ui/`: responsive UI with the existing premium layout, theme toggle, topic cards, Markdown rendering, searchable chats and optional browser voice
- `assistant.py`: shared RAG, prompt construction, real-time Groq streaming and citation filtering
- `rag_core.py`: existing topic-aware BM25 and optional FAISS retrieval
- `run_chat.py`: simple terminal alternative
- `data/`: original 14-phase roadmap dataset ZIP (already included)
- `roadmap_additions/`: supplemental learning material
- `tests/`: repeatable offline tests

This standalone version brings the user's existing premium workspace design back into DataScienceGPT and retains the improved notebook and RAG engine. Conversations remain in the current Streamlit session; a full refresh or server restart may lose history. Only UI preferences are stored in browser storage. API keys are not stored in browser storage. The earlier project/repository is unchanged. No separate FastAPI process or localhost iframe is required.

## 1. Create a Python environment on macOS

Extract the ZIP into Downloads, then open Terminal:

```bash
cd ~/Downloads/DataScienceGPT_Backend_Upgrade
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.11 or 3.12 is recommended, particularly if using the optional FAISS/embedding packages. Existing compatible environments may also work.

## 2. Configure Groq

Use https://console.groq.com/keys to create your own API key. Copy the example configuration only if a local .env does not exist:

```bash
cp -n .env.example .env
nano .env
```

Fill in the following values in the editor (replace the placeholder with your new key):

```dotenv
GROQ_API_KEY=YOUR_NEW_KEY
GROQ_MODEL=openai/gpt-oss-20b
```

Save with Control+O, Enter, Control+X. Never share or commit the key. If a previous API key was visible in a screenshot or Git, revoke it and create a new one. The default model is a configurable choice; select a model ID enabled in your own Groq account. The notebook also prompts for a hidden key if not configured, and Streamlit has a password input in AI settings. For cloud use, set the key and model in the app's Secrets settings.

## 3. Run the notebook in VS Code

1. Open the whole extracted DataScienceGPT_Pro folder in VS Code.
2. Open DataScienceGPT.ipynb.
3. Click Select Kernel → Python Environments → choose .venv/bin/python.
4. Run the notebook cells in order.
5. Select the language and answer style when the final cell prompts.
6. Ask a question, press Enter, and watch the actual model response stream. Ask another question when the prompt returns. Type exit when finished.

For browser-based JupyterLab instead:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter lab
```

## 4. Run the Streamlit chatbot (optional)

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 while the terminal process is running. If you use Streamlit Community Cloud, deploy app.py from the root of your new repository, including data/ and requirements.txt. Configure secrets there, not in a committed .env file. A public app using a server-side key consumes your own Groq quota; restrict access or add appropriate usage controls before public production deployment.

Optional terminal chat:

```bash
python run_chat.py
```

## 5. Try these questions

- What is F_score?
- What is a confusion matrix? Explain with a practical example.
- Why is Python used for ML and Generative AI?
- How does gradient descent work?
- Write a SQL query using ROW_NUMBER().
- Explain RAG and vector databases.
- Give me five interview questions about overfitting.
- What is photosynthesis? (general answer, no matching roadmap passage)

The model receives the exact current question. Prior turns are intentionally not included, so ask self-contained questions rather than ambiguous follow-ups such as "explain more". The UI retains messages for the current session; click New chat to clear them.

## How the AI works

```text
User question
    ↓
Topic-aware retrieval from 14-phase roadmap or uploaded documents
    ↓
Current question + selected excerpts + language/style → Groq
    ↓
Real content deltas → Jupyter display / Streamlit / terminal
    ↓
Cited source passages or labeled general AI explanation
```

BM25 retrieval works without a model download. Optional semantic retrieval:

```bash
python -m pip install -r requirements-semantic.txt
```

Switch to semantic in the notebook or UI. First use may download an embedding model and may take longer. If that fails, the app uses BM25. The existing embedding model is primarily English-oriented. Telugu/Hindi answers are supported by the LLM, but retrieval for non-English queries may be less reliable. The default roadmap and private uploads are separate; the application sends retrieved excerpts and the question to Groq, not the entire dataset. Do not submit confidential information.

## Troubleshooting

| Problem | Action |
| --- | --- |
| Rate limit (429) | Wait the indicated retry time; daily limits require quota reset. Lower the token budget or number of passages. |
| Missing/rejected key (401) | Set the correct key in the project's .env or settings, then rerun. |
| Model unavailable (404) | Change GROQ_MODEL to a model enabled for your account. |
| Dataset missing | Keep the included data/ directory in the extracted project. |
| Python not found | Use python3 to create the virtual environment, then activate it. |
| Missing package in notebook | Select the same virtual environment kernel, or run the notebook's installation cell. |
| Truncated answer | Ask a narrower question or increase the completion budget. |
| No answer from Groq | Check your account, network, key and model settings. No dummy answer is substituted. |

## Test

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

This project generates answers in real time and can optionally retrieve web snippets; it does not guarantee the accuracy of every answer. Citation presence is not an entailment guarantee. General answers come from the selected LLM, not verified sources. Live requests require your own valid key, available quota, network access, and a currently available model. For actual legal/medical/financial issues, verify with an appropriate qualified professional.

## Answer-format and LangGraph update

The live engine now unwraps accidental JSON answer envelopes incrementally, repairs
legacy single-backtick multiline code blocks at the end of the answer, recognizes
both ASCII and alternate citation syntax, and ranks multi-topic passages ahead
of unrelated standalone definitions. The roadmap has the expanded source collection and passage index, including a dedicated LangGraph workflow lesson based on official
LangGraph documentation.

The normal chatbot remains a one-call real-time generator. Citation ID checks
do not validate the factual support of claims. The optional educational LangGraph
example adds a separate evidence review and a maximum of two attempts; it withholds
unreviewed drafts and uses extra API quota. It is not enabled in the main chatbot.

```bash
python -m pip install -r requirements-langgraph.txt
python -m examples.langgraph_rag
```

With the optional dependency installed, the offline graph tests also cover
approval, bounded retries, and insufficient evidence. A real reviewer is fallible;
live response accuracy and performance require your own account and validation.

## Premium workspace

The welcome screen contains 15 learning topics; choose a topic or enter any other
question in the composer. Language and theme can be changed from the sidebar,
and Settings includes response style, retrieval engine, relevant passage count,
Groq model, API key, and answer budget (default 3,000 completion tokens, including
model reasoning when applicable). Select 4,000 for lengthy code if quota permits.
Press Stop to request cancellation, and Regenerate to make another provider request.
Text is generated by the actual Groq model and streamed to the interface through
the Streamlit component bridge; progress polls are approximately 400 ms apart, plus
rerun overhead. No test fixture is used in app.py.

Browser voice uses SpeechRecognition and SpeechSynthesis, which require
a compatible browser, microphone permission and installed voices. Click the
microphone for a question, or Voice chat to dictate, submit, hear the completed
answer and resume listening. Voice is optional; Chrome support and audio quality
depend on the browser/device. Some browsers or Streamlit iframe permission
policies may block speech. If that occurs use text chat; no secret hosted
speech service is required. Browser recognition may use the browser vendor's
speech service.

Uploads are limited to 8 MB total in the premium interface. Relevant excerpts can
be sent to Groq; an upload replaces the built-in reference collection until reset.
Do not upload secrets. The LangGraph examples can be run separately, and the Pro workspace supplies the new example to the model for matching code requests. Advanced review is now an optional second model call in the main chat.

Fallback interface: `python -m streamlit run native_app.py`.

Frontend simulated checks (optional, with Node.js installed):
```bash
node tests/test_cloud_frontend.cjs
node tests/test_renderer.cjs
node tests/test_voice.cjs
```

## Advanced update: live general Q&A and quality checks

In Settings, choose **Live · one API call** (default) or **Advanced · model
review**. The second option streams an initial draft and then streams a revised
answer from a second Groq call. It can correct mistakes but is not an independent
fact-check. If review fails or is cancelled, the initial draft is retained and
identified as unreviewed. Review doubles the number of generation requests and
can increase token usage substantially. If quota is limited, use Live.

Hybrid retrieval now uses reciprocal rank fusion with stable chunk IDs (and a
heuristic semantic relevance threshold). BM25 is still the default, so the base
installation works without downloading embeddings. Additional Telugu technical
aliases improve selected roadmap lookups; this is not full Telugu translation.

Completed fenced Python code is parsed with Python's AST parser. The check never
executes AI-generated code, and cannot establish correct imports, package versions
or runtime logic. The UI shows the syntax-check outcome. The review mode and code
diagnostics are implemented in the premium Streamlit workspace; the notebook includes optional repair and search arguments; the CLI retains live single-call generation.

Use the 6,000 completion-token option only for lengthy code if your model and
quota permit; an answer can still be incomplete. If you get a 429, use a lower
budget or wait until your provider's rate limit resets. Never keep submitting
requests automatically to bypass the limit.

The chatbot can answer other subjects using general LLM knowledge, but will not
invent an answer when unsure. Live web search is disabled by default; it can be enabled using the Pro settings. Current events
or facts requiring external verification are not guaranteed. All general
answers remain clearly distinguished from retrieved source material.

New files: `quality.py` (RRF, retrieval metrics and safe code diagnostics),
`roadmap_additions/03_advanced_rag_quality.md`, and
`tests/test_advanced.py`.

## Pro update — general Q&A, web search, and technical code review

The main workspace now offers three answer-quality choices:
- **Live**: one streamed Groq call. Local checks run after generation.
- **Smart repair**: a second Groq call only if the draft contains static code warnings.
- **Advanced review**: always request one second-pass model review.

The checker uses Python AST + Pyflakes for syntax and selected undefined names,
plus explicit heuristics for known imaginary LangGraph/FAISS APIs. It does not
import or execute AI-generated code. Snippets may be incomplete by design, so
warnings are not conclusive. A reviewed answer is not independently verified;
a revision with more detected warnings is discarded. A legitimate API might
change after the bundled rules were written. Do not run untrusted generated code.

For an explicit request for LangGraph RAG implementation code, the app supplies
the bundled source `examples/agentic_hybrid.py` as a high-priority reference.
It uses the actual project's roadmap retriever and Groq streaming engine, real
StateGraph conditional edges, a bounded retry with query expansion, and a
general-knowledge fallback when validation fails. Offline tests exercise its
graph with injected dependencies; no live provider answer was verified.
Run from project root:

```bash
python -m pip install -r requirements-langgraph.txt
python -m examples.agentic_hybrid
# Optional semantic + keyword RRF (embedding download required):
python -m pip install -r requirements-semantic.txt
python -m examples.agentic_hybrid --hybrid
```

### Optional live web search

1. Create your own Tavily API key at https://app.tavily.com/.
2. Add `TAVILY_API_KEY=YOUR_KEY` to the local .env (or set it in Streamlit Cloud secrets).
3. In workspace Settings choose Live web search → On, then Save.
4. Ask your question. One Tavily search retrieves up to three snippets, which are
   supplied to Groq with the available roadmap excerpts. Click cited source links
   to read and verify the originals. Turn search off when it isn't needed.

Only the current question is sent to Tavily, not uploaded document text or chat
history. Relevant uploaded excerpts and the question may be sent to Groq.
Search is off by default; enabling it uses the search provider's own quota.
Do not submit confidential questions. Search errors are reported and generation
continues using available documents/general knowledge. Current facts without
support should be marked uncertain. Search is not proof that a claim is true.

Notebook examples:
```python
ask("Explain multi-agent RAG using LangGraph with runnable Python code",
    quality="repair", max_tokens=4000)
ask("What are the latest Python releases?", web=True)
```

Technical references used to guide the implementation:
https://docs.langchain.com/oss/python/langgraph/use-graph-api
https://docs.tavily.com/documentation/best-practices/best-practices-search
