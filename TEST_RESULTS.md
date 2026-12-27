# Complete merged build: test status

- Previous backend upgrade: 39 selected offline tests passed, 5 skipped because LangGraph was unavailable; 3 Node frontend simulations passed.
- This complete archive was extracted into a fresh temporary folder and checked: Python source compilation succeeded; 12 backend regression tests passed, 2 optional LangGraph tests skipped because LangGraph is unavailable here.
- The user's Mac log independently showed the two optional LangGraph tests passing. The previous missing-roadmap error was due to running a backend-only archive; the complete archive now includes the missing dataset and app.py.

No real Groq or Tavily calls were made in this environment. Full UI startup, real FAISS/model download, browser voice playback and actual AI answer correctness still depend on the local environment, credentials and provider quota. See START_HERE.md.
