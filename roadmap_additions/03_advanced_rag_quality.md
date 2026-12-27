# Advanced RAG retrieval architecture and evaluation

## Retrieval design: hybrid search, metadata filtering, query decomposition, reranking
Hybrid retrieval combines sparse term matching and dense semantic similarity. BM25
finds exact words, names and identifiers. Dense embedding search finds semantically
related text. Embed the indexed passages and the query with the same compatible
encoder. With normalized vectors, a dot product ranks by cosine similarity.
Metadata filters enforce eligibility (tenant, permission, date, document type) on
all retrieval paths, including decomposed subqueries. Never reintroduce documents
that failed the filter. Keep stable chunk IDs. Use bounded candidate counts and
deduplicate before final selection. Query decomposition is useful for multi-part
questions but can add latency or change intent. Evaluate it on real queries.

## Reciprocal rank fusion (RRF)
Combine independent rankings of the same stable document or chunk identifiers.
For each ID, RRF score is the sum of 1 / (k + rank) over lists containing that ID,
where rank starts at one and k is a positive smoothing constant (often 60).
Missing IDs contribute zero for that list. Do not add scores by array index:
different lists may order different documents. BM25 scores and dense cosine scores
have different scales and do not need to be directly comparable for RRF.
This project's quality.py contains a runnable reciprocal_rank_fusion function.
For ranked lists [A,B,C] and [C,D,A], both A and C get two contributions.
A and C tie with k=60; B and D have one contribution each.
Fusion is a candidate-ranking strategy, not a factual guarantee.

## Cross-encoder reranking and contextual compression
A bi-encoder embeds queries and passages independently, making vector search efficient.
A cross-encoder jointly scores a query-passage pair; it can improve relevance on
a bounded candidate pool but adds computation. For common SentenceTransformers
CrossEncoder models, construct pairs [(query, passage), ...], call predict(pairs),
and rank matching candidate IDs by score. Score shape and interpretation depend
on the model configuration; do not blindly use a second logit. Benchmark scores
and thresholds on held-out queries. Cross-encoder reranking is optional, not
always better. Extractive compression selects relevant spans and preserves
provenance. Abstractive compression can introduce errors; verify compressed text
against original excerpts. A fixed-length embedding vector is not readable context
for an ordinary text LLM. Preserve text, source IDs, metadata and any page numbers.

## Retrieval metrics and numerical example
Let relevant = {A,C} and retrieved at k=3 = [A,B,D].
Precision@3 = 1/3 because one of three slots is relevant.
Recall@3 = 1/2 because one of two relevant documents was retrieved.
Reciprocal rank@3 = 1 because the first hit is at rank one.
MRR is the mean reciprocal rank across a labeled set of queries.
With relevant = {A} and the same retrieved list, Precision@3 = 1/3 and
Recall@3 = 1. When fewer than k items are returned, specify whether precision
uses k slots (this project's choice) or returned count. Handle empty labels with a
documented convention. Evaluate retrieval metrics separately from answer quality,
citation support, abstention quality, cost, and end-to-end latency.
Do not claim higher accuracy without measuring on unseen labeled data.

## Real-time generation, review and recovery
Send the latest question plus bounded retrieved excerpts to the LLM. An ordinary
question may be answered from general knowledge if retrieved documents are not
relevant, with a clear distinction from document-grounded facts. Requests about
live facts need current external sources; model text streaming is not web search.
Review mode makes a second model call to critique and improve the draft, including
citations, calculations and code. The same LLM can repeat mistakes; independent
evaluation and tests are still necessary. A model's review is not execution.
Local syntax analysis such as ast.parse checks Python grammar without running
untrusted code; it cannot detect all undefined symbols, package/API incompatibilities
or runtime failures. If review is interrupted or rate limited, label the original
draft as unreviewed. Keep retries bounded and honor provider retry guidance.
