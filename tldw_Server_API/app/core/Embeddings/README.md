# Embeddings

## 1. Descriptive of Current Feature Set

- Purpose: OpenAI-compatible embeddings API with production safeguards and a Redis Streams worker for media embeddings stages (Jobs remains the root status/billing record). Focus on reliability (circuit breaker, retries), performance (TTL cache, connection pooling, batching), and observability (metrics, health, DLQ tools).
- Covering ADR: `Docs/ADR/022-embeddings-api-and-media-pipeline.md`
- Capabilities:
  - OpenAI-compatible embeddings endpoint with provider auto-detect (OpenAI, HuggingFace/Transformers, ONNX, Local API)
  - TTL cache, request batching, connection pooling, per-provider circuit breakers
  - Policy/fallback chain, model warmup/download admin ops, rate limiting/backpressure
  - ChromaDB per-user vector storage; optional pgvector via RAG adapters
  - Re-embed/compaction services; DLQ visibility and requeue controls
- Inputs/Outputs:
  - Input: `CreateEmbeddingRequest` with `input` (str | list[str] | token arrays), `model`, optional `encoding_format`, `dimensions`
  - Output: `CreateEmbeddingResponse` (OpenAI-style) with `data[*].embedding` floats or base64
- Related Endpoints:
  - Routes: `tldw_Server_API/app/api/v1/endpoints/embeddings_v5_production_enhanced.py`
  - Create embeddings — `create_embedding_endpoint`; batch — `create_embeddings_batch_endpoint`
  - List models — `list_embedding_models`; model info — `get_embedding_model_info`; providers config — `get_embeddings_providers_config`
  - Cache clear — `clear_cache`
  - Collections (create/list/delete/stats) — `create_collection`, `list_collections`, `delete_collection`, `get_collection_stats`
  - Health — `health_check`
  - A single or bulk DLQ requeue returns the new Redis `live_entry_id`. The source stream and entry ID identify one publication. Retry with the same overrides after a lost response. Changed overrides or destinations return HTTP 409 or a bulk `conflict` result.
  - Records with a quarantine state require explicit approval. A successful delete removes the source and its state together and keeps a replay receipt for 24 hours. Retained entries keep their state and receipt. To remove one later, request deletion with the same overrides. Cleanup rechecks quarantine and does not republish. A retry returns the original live ID even if the worker already consumed it. Recover a subsequent failure using its new DLQ entry ID.
  - DLQ/state/control — `list_dlq_items`, `requeue_dlq_item`, `requeue_dlq_bulk`, `get_dlq_stats`, `set_dlq_state`, `control_stage`
  - Workers and admin routes use `EMBEDDINGS_REDIS_STREAM_<STAGE>` for each live stream. Its dead-letter stream defaults to the live name plus `:dlq`. With `EMBEDDINGS_REDIS_DLQ_PREFIX` set, failures go to `<prefix>:<stage>`. Use matching settings for the API and workers.
  - To recover failures written to `embeddings:dlq:<stage>` before upgrading, temporarily set `EMBEDDINGS_REDIS_DLQ_PREFIX=embeddings:dlq` on the admin service. Review, approve and requeue those entries into the configured live streams. Restore the normal prefix to see current failures. The two sets of streams stay separate and no entries are moved automatically.
  - Media embeddings — tldw_Server_API/app/api/v1/endpoints/media_embeddings.py (`generate_embeddings`, `get_embeddings_status`, `delete_embeddings`)
- Related Schemas:
  - `CreateEmbeddingRequest` — tldw_Server_API/app/api/v1/schemas/embeddings_models.py
  - `CreateEmbeddingResponse` — tldw_Server_API/app/api/v1/schemas/embeddings_models.py

## 2. Technical Details of Features

- Architecture & Data Flow:
  - API: `embeddings_v5_production_enhanced.py` holds the routes, request models and DLQ/admin handlers only
  - Request flows: `api/v1/utils/embeddings_requests.py` (single and batch create, model info, backpressure and quotas, orchestrator path)
  - Execution: `core/Embeddings/request_execution.py` (BYOK credentials, adapter calls, OAuth 401 retry), `request_policy.py` (allowlists, tokens, dimensions)
  - Runtime: `core/Embeddings/provider_runtime.py` (`create_embeddings_batch_async`: cache, circuit breaker, vector validation)
  - Engine: `Embeddings_Server/Embeddings_Create.py` provides provider adapters, batching, warmup, and model storage resolution
  - Vector store: `ChromaDB_Library.py` manages per-user collections and safe pathing; pgvector via RAG vector store factory
  - Redis worker: `services/redis_worker.py` (media embeddings via Redis Streams; root Jobs status)
- Key Components:
  - Circuit breaker and registry — `tldw_Server_API/app/core/Infrastructure/circuit_breaker.py`
  - Connection pooling — `connection_pool.py` (aiohttp clients)
  - Request batching — `request_batching.py`
    - In-process local batches call the sentence-transformer encoder once per ordered batch. The model uses the same device and vector settings as individual requests.
    - Each `AsyncLocalProvider` counts loads in progress toward `resources.max_models_in_memory`. Requests for another model wait when every slot is busy. Eviction considers idle models only, starting with expired or least recently used entries. Cancellation during a load or encode keeps the slot occupied until the worker exits.
  - Cache — `multi_tier_cache.py` (TTL, size, hit/miss metrics)
  - Rate limiting/backpressure — `rate_limiter.py`, per-endpoint limiters
  - Services — `services/redis_worker.py` (media + content stages), `services/jobs_worker.py` (legacy Jobs worker), `services/vector_compactor.py`
- Data Models & DB:
  - ChromaDB per-user collections; helpers in `vector_store_meta_db.py`, `vector_store_batches_db.py`
- Configuration:
  - Throughput/limits: `EMBEDDINGS_MAX_BATCH_SIZE`, `EMBEDDINGS_REQUEST_TIMEOUT`
  - Cache: `EMBEDDINGS_CACHE_TTL_SECONDS`, `EMBEDDINGS_CACHE_MAX_SIZE`, `EMBEDDINGS_CACHE_CLEANUP_INTERVAL`, `EMBEDDINGS_TTLCACHE_DAEMON`
  - Policy/fallback: `EMBEDDINGS_ENFORCE_POLICY`, `EMBEDDINGS_ENFORCE_POLICY_STRICT`, `EMBEDDINGS_ALLOW_FALLBACK_WITH_HEADER`
  - Dimensions: `EMBEDDINGS_DIMENSION_POLICY` (reduce|pad|ignore)
  - Backpressure: `EMBEDDINGS_RATE_LIMIT`, `EMB_BACKPRESSURE_*`, Redis `REDIS_URL`
  - Model ops: `PRELOAD_EMBEDDING_MODELS`, `AUTO_DOWNLOAD_MODELS`, `TRUSTED_HF_REMOTE_CODE_MODELS`
  - Redis pipeline: `EMBEDDINGS_REDIS_STREAM_*`, `EMBEDDINGS_REDIS_GROUP_*`, `EMBEDDINGS_REDIS_WORKERS_*`, `EMBEDDINGS_REDIS_ALLOW_STUB`

  - Testing: `TESTING`, `USE_REAL_OPENAI_IN_TESTS`, `CHROMADB_FORCE_STUB`
- Concurrency & Performance:
  - Batching by `MAX_BATCH_SIZE`; connection reuse; async I/O; per-provider breakers
  - Cache avoids duplicate embeddings across requests; key includes text/provider/model/dimensions
- Error Handling:
  - 4xx for validation/policy; 429 rate limits; 5xx or 503 on provider failures (with breaker trip)
  - DLQ encryption optional via `dlq_crypto.py`
  - Admins can list failures newest first with `GET /api/v1/embeddings/dlq`. The optional `job_id` filter applies before the `count` limit (1–500). Each call scans up to 1,000 entries. Pass `next_cursor` as `cursor` with the same stage and filter until it is null, even after an empty page. It identifies the first unseen Redis entry.
  - The preview shows operational identifiers, retry counts, stage, failure time, recognized error categories and quarantine state. It hides raw fields outside that list, payload copies, operator notes and free-form errors. The original record remains available for requeue. Malformed payloads and envelopes larger than 1 MiB have a null preview. Two workers per process handle decoding. Supported encryption formats include legacy SHA-256 and scrypt with N of 4096 or 16384, r of 8, p of 1 and a 32-byte key.
- Security:
  - AuthNZ on all endpoints; RBAC limiter on create; admin-only for cache/model admin ops
  - No logging of raw inputs or secrets; audit via adapters when present

### Redis Streams delivery

The stage workers support Redis 6 and later. The producer publishes a root/stage once within
`EMBEDDINGS_REDIS_IDEMPOTENCY_TTL` (seconds, default 86400). A forced request publishes a new entry.
Retrying a failed keyed dispatch readmits its Jobs root under the existing identity, queue and quota
rules. A pre-upgrade bare marker is reconciled against its retained stage stream
in pages of 100 entries. Keep that stream history while retrying old dispatches.

Each worker alternates idle pending and fresh batches. `EMBEDDINGS_REDIS_BATCH_SIZE` defaults to
one and is capped at 100. `EMBEDDINGS_REDIS_RECLAIM_IDLE_MS` defaults to 300000 milliseconds.
A separate connection renews delivered entries during slow stages and local computation. Each
worker instance uses a unique Redis consumer name. Redis 6.0 uses bounded XPENDING pages with
idle-checked XCLAIM. Redis 6.2 and later use XAUTOCLAIM. Stop old consumers when upgrading
so the entire pool uses the same ownership and handoff protocol.

A pending entry retains its stage decision until its successor, retry or dead-letter handoff and
acknowledgement succeed. Jobs owns the durable terminal status. Providers and local artifacts may
run again if the process dies before saving the stage result. Configure Redis persistence for the
deployment's durability requirements and retain unacknowledged stream entries.

The default dead-letter stream for each stage is its live stream plus `:dlq`. The worker and
admin requeue routes honor `EMBEDDINGS_REDIS_DLQ_PREFIX` as an explicit prefix followed by the
stage name. To recover earlier default worker records, temporarily select `embeddings:dlq` as
the prefix on the admin service. Authenticated requeue binds the selected failure to the new
stream entry. The Jobs root retains its identity and records the recovery outcome, including for
legacy failures that match the original owner and error. The admin response includes the new live
entry ID and root UUID when available. Repeating an operator submission while that entry remains
pending returns the same live ID. The opt-in process-local Redis stub is for development and does
not retain pending deliveries across processes.


## 3. Developer-Related/Relevant Information for Contributors

- Folder Structure:
  - API endpoint and admin ops in endpoints file; engine under `Embeddings_Server/`; infra in core files; workers/services/DB helpers organized by concern
- Extension Points:
  - Add a provider adapter in `Embeddings_Create.py`; register in provider factory; expose in models listing
  - Extend admin ops for model warmup/download; wire policy in endpoints
  - Add worker stages or DLQ processors by defining message schema and worker loop
- Coding Patterns:
  - Lazy-load heavy deps; avoid import-time failures; prefer DI for storage/DB
  - Emit Prometheus metrics via provided helpers; use circuit breaker wrappers for provider calls
  - Keep logs high-level; redact payloads; attach audit context where available
- Tests:
  - E2E — tldw_Server_API/tests/e2e/test_embeddings_e2e.py:1
  - Claims/Chroma helpers — tldw_Server_API/tests/Claims/test_claim_embeddings_chroma.py:1
  - RAG integration — tldw_Server_API/tests/RAG_NEW/integration/test_retriever_pgvector_multi_search.py:1
  - Usage reporting — tldw_Server_API/tests/Admin/test_llm_usage_endpoints.py:1
- Local Dev Tips:
  - Create embeddings: `POST /api/v1/embeddings` with `{ "model": "text-embedding-3-small", "input": "hello" }`
  - List models/providers: `GET /api/v1/embeddings/models` and `/embeddings/providers-config`
  - Use `x-provider: huggingface` and a HF model id to target Transformers backend
- Pitfalls & Gotchas:
  - `dimensions` applies only to models that support it (OpenAI t-e-3 family); HF/ONNX outputs are fixed
  - Policy enforcement may block unknown providers/models; set enforcement flags accordingly in dev
  - Backpressure may reject requests when queues are deep; check health and stage status endpoints
- Follow-up candidates:
  - Expand pgvector-first pathway and tests; unify Chroma/pgvector adapters
  - Stabilize re-embed scheduling; improve compactor heuristics
  - Extend providers list and add auto-tuning for batch sizes per model

---

Example Quick Start

```bash
curl -X POST http://127.0.0.1:8000/api/v1/embeddings \
  -H "Content-Type: application/json" -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -d '{"model": "text-embedding-3-small", "input": "Embeddings test"}'
```

### Async service cache policy

`AsyncEmbeddingService` reads the `cache` section of the simplified embeddings configuration. A disabled cache, a nonpositive `ttl_seconds` or a nonpositive `max_size` skips tier creation, lookups and writes. The cache health check reports disabled caching as healthy. Use `use_cache=False` to bypass both lookup and writeback on one single or batch call. Explicit credentials continue to bypass shared caches.

Enabled services share storage only under matching TTL and entry limits. The policy namespace uses a subdirectory of `cache/l2` and a distinct Redis prefix. Changing retention starts a cold cache. It does not purge files from earlier policies. The configured `max_size` is an entry limit per tier alongside existing byte limits. Memory and disk evict by last access. Redis tracks the most recent writes in a sorted set under the same prefix, with an expiring sequence counter. The remote cache needs string, sorted-set, expiry and deletion commands.

A write with an explicit TTL shares a deadline across tiers. Promotion may shorten this lifetime to the destination tier’s default. It cannot extend the original deadline. Standalone `MultiTierCache` users retain independent TTL defaults for writes without an explicit TTL. Redis values from before deadline tracking remain readable until Redis expires them and skip promotion.

Each tier independently admits values it can hold. A successful larger replacement invalidates superseded upper-tier values. If no tier accepts the replacement, the previous value remains available.
