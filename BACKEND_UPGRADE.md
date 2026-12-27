# DataScienceGPT — backend upgrade

This complete archive combines the original DataScienceGPT Pro application with the previously supplied advanced backend update. It includes app.py, the original roadmap dataset, the full premium UI and voice scripts, notebook, examples and tests. No original Pro download is required. No private API keys or virtual environment are included.

## Install on your Mac

Follow START_HERE.md. Extract the complete archive into Downloads, using the folder name DataScienceGPT_Backend_Upgrade, and reuse your existing .venv. Do not run the old backend-only overlay instructions.

## What changed

- The premium chat still streams actual provider output; ordinary questions remain open to general LLM knowledge when the roadmap lacks relevant evidence. No fabricated live search or dummy AI answers.
- Matching broad LangGraph/Agentic RAG implementation requests show the exact bundled project file and live model explanation separately. Model-generated fenced code is omitted on that reference route, preventing the model from replacing it with an invented implementation. The supplied example runs against the existing project's backend and data, not as a standalone script copied into an empty directory. It does not satisfy arbitrary custom architectures or other providers; those requests use normal generation. It is not a guarantee that all prose is correct.
- Bounded local subquery decomposition and RRF fusion supplement weak multi-part retrieval, without additional LLM calls. Exact short queries and strong matches retain the existing retrieval path.
- Expanded AST-based checks catch known erroneous LangGraph imports, BM25 persistence/retriever methods, and selected chat/FAISS API misuse. Pyflakes checks undefined names when installed, with a limited symbol-table fallback. Checks are non-executing, incomplete and may produce false positives.
- On an incomplete length-limited stream or static code warnings in an implementation request, the premium workspace can make one compact correction request. Smart repair checks any static warning, and Advanced review requests a second model pass. If recovery fails, the original partial text and error remain visible. An API success or review is not evidence that the generated program works. The existing Live mode label describes the normal one-request path; exceptional recovery may require another call.
- Groq may be retried once only before any visible text and only with an explicit retry window of at most three seconds. Daily quota, authentication failure, long waits, and partial streams do not trigger that retry. The provider's limits remain authoritative.
- Web search is still off by default and requires TAVILY_API_KEY. When enabled for recognized library/API coding questions, it requests results from relevant official documentation domains. Only the question is sent to Tavily. Search snippets are not verified full documentation pages, and no internet access is guaranteed.
- The separate LangGraph example now has bounded retry/rewrite/recover routes and stops on provider failures. It uses actual BM25 plus FAISS/RRF when hybrid dependencies and model are available. It has an optional LLM query rewrite flag. The premium workspace is still its existing Python session/thread orchestration, not converted into a LangGraph graph. This preserves compatibility with the Streamlit component and streaming behavior.

## Recommended test in the chatbot

Settings: English, Detailed explanation, Hybrid retrieval, 3 relevant passages, Smart repair, 3000 token budget. Enable live web search only when you have configured Tavily and want the question sent to it. Try:

> Design an Agentic RAG system using LangGraph, FAISS, BM25 and Groq API. Implement hybrid retrieval, query rewriting, answer validation and automatic error recovery. Provide complete runnable Python code using valid library functions, installation commands and a practical example.

The matching reference route shows source from examples/agentic_hybrid.py, then live explanation. To actually run that source from the project root:

```bash
python -m examples.agentic_hybrid --hybrid
```

Optional additional provider query-rewrite request:

```bash
python -m examples.agentic_hybrid --hybrid --rewrite-llm
```

Without --hybrid, it uses keyword retrieval. This CLI graph returns the final model-reviewed result (not token-streamed through the console), unlike the premium chat UI. All reviews are fallible; validate code against the target environment.

Test a normal unrelated question, such as "What is photosynthesis?", to confirm general AI fallback. Current or high-stakes answers may require external verification. Do not force the model to invent an answer when uncertain.

## Verification performed

- Python compilation of the changed modules and tests.
- Selected offline suite: 44 tests discovered; 39 passed and 5 skipped for missing LangGraph dependency. Includes 12 passing new regression tests, actual roadmap ingestion (141 source records, 1,256 passages), mocked provider streaming, API warning detection, exact source rendering, bounded retry, truncated-answer recovery, and existing session behavior.
- Three existing Node simulations passed: Streamlit component handshake/progressive updates, Markdown/code rendering, and voice controls.
- The complete suite could not run in this environment because Groq SDK, Streamlit and LangGraph are not installed and dependency installation was unavailable. The graph's actual runtime, full Streamlit UI, live Groq/Tavily, real Hugging Face embeddings/FAISS, browser voice playback and actual generated code were not executed. Hybrid ranking was checked using a deterministic embedding fixture and NumPy fallback. Run the full suite on your Mac after installing its dependencies:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

The update does not guarantee factual accuracy, code execution, zero hallucinations, or unlimited API usage. Your chatbot should communicate uncertainty.
