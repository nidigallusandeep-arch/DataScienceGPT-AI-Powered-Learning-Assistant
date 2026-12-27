# Design a multi-agent system using LangGraph for document retrieval, answer generation, validation and error recovery

A stateful RAG workflow can assign separate responsibilities to retrieval, generation, evidence validation and recovery nodes. A deterministic retriever is a workflow node, not necessarily an autonomous agent. Use a TypedDict state schema and import StateGraph, START, END from langgraph.graph. Nodes accept state dictionaries and return partial dict updates; call graph.invoke(initial_state), then read result["answer"]. Async nodes use await graph.ainvoke(initial_state). Reference: official Graph API guide, https://docs.langchain.com/oss/python/langgraph/use-graph-api.

## Document retrieval, answer generation, validation and error recovery architecture

START -> retrieve -> generate -> validate. An approved answer routes to END. A rejected answer can route back to retrieval for a broader search, up to a bounded retry limit. A non-retryable provider error, insufficient evidence, or exhausted retry budget routes to recovery then END. Store question, retrieved passages with IDs, draft, review status, attempt count and error in shared state. Do not use length or arbitrary keywords as evidence validation; check relevance, citations, factual support and consistency. A separate model reviewer is useful but fallible. Do not claim review guarantees accuracy.

## LangGraph supported Python StateGraph API and shared state

Use a TypedDict (or another supported state schema) and import StateGraph, START and END from langgraph.graph. Nodes receive the state mapping and return a dict of updated keys. For example, a synchronous node returns {"sources": retrieved_passages}. Read fields with state["question"], not state.question. Compile the builder and run graph.invoke(initial_state); read result["answer"]. Async nodes require an async invocation such as await graph.ainvoke(initial_state). Do not import a generic State superclass from langgraph.graph or route to the literal string "end". Use END. Reference: https://docs.langchain.com/oss/python/langgraph/overview.

## LangGraph conditional edges for document retrieval and recovery

A minimal wiring example (the node functions and RAGState schema must first be defined):

```python
from langgraph.graph import StateGraph, START, END
builder = StateGraph(RAGState)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_node("validate", validate)
builder.add_node("recover", recover)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", "validate")
builder.add_conditional_edges("validate", route, {
    "approved": END,
    "retry": "retrieve",
    "stop": "recover"
})
builder.add_edge("recover", END)
graph = builder.compile()
result = graph.invoke({"question": question, "attempts": 0})
```

## LangGraph production considerations for answer validation and error recovery

Use bounded retries with a counter, explicit error categories, timeouts and trace logs. Retry evidence failures by retrieving better passages; honor retry-after for provider rate limits, rather than loop endlessly. Return a clear failure when sources are insufficient. Keep unapproved drafts private when a strict validator is required. Default graph state shares data during a single execution; durable resume requires a configured checkpointer and thread ID. Streaming token output is distinct from streaming state updates. With strict evidence approval, stream progress events but withhold draft text until accepted. Measure retrieval recall, evidence support, answer quality, latency, cost and failure rate. For an educational runnable implementation, see the bundled optional examples/langgraph_rag.py.
