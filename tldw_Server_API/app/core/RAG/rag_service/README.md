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

## Query classification

When query classification is enabled, greeting-only requests and simple arithmetic bypass retrieval without calling the classifier provider. A punctuated salutation such as “Hi,” is removed before classifying the remaining question with its conversation history. Ambiguous prefixes such as “Hello Kitty” stay in the query.

The classifier accepts JSON booleans and the text values `true` and `false` for each route. A skip decision disables every search route. A malformed provider decision sends the original query to local retrieval only, including when the conversation has history. If the provider is unavailable, the existing keyword heuristics select the routes.

## Service Module Map

- `database_retrievers.py` - retrieval across media, notes, characters, chats, kanban, and SQL-backed sources
- `query_expansion.py` - acronym, synonym, domain, and entity expansion helpers
- `synonyms_registry.py` - dictionary lookup shared by expansion and SQLite FTS. A corpus name starts with a letter, digit, underscore or hyphen and can also contain spaces and dots. The selected configuration directory (`TLDW_CONFIG_PATH` before `TLDW_CONFIG_DIR`) is searched for `Synonyms/<corpus>.json`, then `<corpus>.json`. The package and repository `Config_Files/Synonyms` directories remain fallbacks. Linked JSON files must stay inside their configuration root. Missing dictionaries leave the default terms in effect.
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
