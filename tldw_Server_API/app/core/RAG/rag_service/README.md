# RAG Service Package

`rag_service/` contains internal modules that support `unified_pipeline.py`. Prefer the public API routes for application clients. Backend code that must call RAG directly should use the active entrypoints in `unified_pipeline.py`.

## Internal Flow

`HTTP request -> request_bundle.build_request_bundle -> unified_rag_pipeline (retrieval + generation) -> post_retrieval_coordinator.coordinate_standard_result_evidence -> response_mapping.rag_result_to_response`

In-tree callers build a `RagRunConfig` and call `run_rag_pipeline(rcfg)`; `unified_rag_pipeline(...)` is the kwargs shim over it (see Pipeline Layout in `Docs/Code_Documentation/RAG-Developer-Guide.md`).

## Auxiliary model calls

HyDE reports `hyde_generation` as `llm` or `heuristic`. The separate `hyde_applied` flag records whether a vector was produced. Provider errors cannot supply search terms, scores, critiques or verification. Check `verification_available` before using a fallback grade or score.

## Active Entrypoints

- `unified_pipeline.py` - `unified_rag_pipeline(...)`
- `unified_pipeline.py` - `unified_batch_pipeline(...)`
- `unified_pipeline.py` - `simple_search(...)`
- `unified_pipeline.py` - `advanced_search(...)`

## Batch query identity

Only identical query strings share work. Each original index receives an independent full result, including citations and verification details. Checkpoint callbacks receive independent snapshots and use the original indices on resume. Progress counts each original index, including duplicates and ordinary failures. With or without checkpoints, cancellation stops admission of queued queries even while a child is cleaning up. The batch waits for active workers and avoids cancelling a worker twice during cleanup. Interrupted indices remain resumable.

For queues with at least three distinct queries and more queries than available slots, optional embedding clustering schedules one query from each topic per round. Similarity affects scheduling only. Missing or malformed vectors leave the input order unchanged. Set `RAG_BATCH_DISABLE_CLUSTERING=1` to skip that pass. `RAG_BATCH_NEAR_DUP_THRESHOLD` controls the cosine threshold (default 0.9).

## Query classification

When query classification is enabled, greeting-only requests and simple arithmetic bypass retrieval without calling the classifier provider. A punctuated salutation such as “Hi,” is removed before classifying the remaining question with its conversation history. Ambiguous prefixes such as “Hello Kitty” stay in the query.

The classifier accepts JSON booleans and the text values `true` and `false` for each route. A skip decision disables every search route. A malformed provider decision sends the original query to local retrieval only, including when the conversation has history. If the provider is unavailable, the existing keyword heuristics select the routes.

## Service Module Map

- `database_retrievers.py` - retrieval across media, notes, characters, chats, kanban, and SQL-backed sources
- `query_expansion.py` - acronym, synonym, domain, and entity expansion helpers
- `semantic_cache.py` and `advanced_cache.py` - cache support
- `advanced_reranking.py` - reranking implementations
- `vector_stores/` - ChromaDB default adapter and conditional PGVector adapter
- `citations.py` - citation formatting and source mapping
- `generation.py` - answer generation support
- `feedback_system.py` - feedback collection support
- `batch_processing.py` - batch execution support
- `health_check.py` - service health checks
- `resilience.py` - retry and circuit-breaker support
- `types.py` - shared RAG data types
- `utils.py` - small helper functions

## Documentation

- `Docs/Code_Documentation/RAG-Developer-Guide.md` - canonical developer guide
- `Docs/API-related/RAG_API_Documentation.md` - endpoint reference
- `tldw_Server_API/app/core/RAG/README.md` - module orientation
