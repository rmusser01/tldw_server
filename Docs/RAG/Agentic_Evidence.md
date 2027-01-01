# Agentic evidence bounds

Both unified RAG search routes use these controls when `strategy=agentic`.

- `agentic_max_tokens_read` limits the assembled source text at an estimate of four characters per token. The limit includes the separators between excerpts. Each provenance entry gives the start and exclusive end of an original source slice. Debug byte counts measure its UTF-8 encoding. Generated answer tokens have a separate limit.
- `agentic_time_budget_sec` starts at tool-loop admission, after coarse retrieval. It covers eligible-document indexing, credential resolution, embedding work, optional planning, and span selection. When time or local capacity runs out, the request can return a bounded prefix of the first eligible document. Cancellation and expired work cannot publish a late chunk or vector cache entry. A synchronous model already executing can run to completion within its held worker slot.
- `agentic_top_k_docs` limits which retrieved documents can be indexed. Provider-backed semantic search embeds the active subgoal, including planner keywords, using the same configured provider and model as the paragraphs. An unavailable provider falls back to hash vectors in the configured local dimension. Owner-scoped provider calls retain their credential isolation.
- The process-local chunk cache uses the effective query, source order and evidence configuration. Timed tool requests and requests involving a planner or provider bypass this final chunk cache. Eligible provider calls can still reuse compatible paragraph vectors. A source or budget change cannot expand the evidence returned by a later request.

Heading offsets follow the original line terminators in Markdown, setext, uppercase and numbered sections.
