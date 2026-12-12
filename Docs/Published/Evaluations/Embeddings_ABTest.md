# Embeddings A/B Testing - Evaluations Module

## Overview
A/B testing of embeddings compares two or more embedding models on the same corpus and queries. The module builds per-arm vector collections, runs queries (vector-only or hybrid), computes retrieval metrics, collects latency statistics, and optionally performs reranking and significance testing.

## v2 Delivery Summary
- Queued execution via Jobs backend with retry/backoff and explicit per-arm build states.
- Automatic cleanup releases vector collections. Completed test status, results, exports and replay keys remain available until the owner deletes the experiment.
- Governance enforcement (allowlists + quotas) at API and worker boundaries.
- Observability via structured logs and Prometheus metrics for arm builds and run durations.
- Export tooling with stable JSON/CSV schema and contract coverage.

## Retrieval judgments

The default `metric_level: "media"` uses integer media IDs in each query's `expected_ids`. For `metric_level: "chunk"`, give each query an `expected_chunk_ids` list with exact indexed IDs such as `["mid101_ch0", "mid101_ch2"]`. The chunk suffix is the zero-based index for that chunking configuration. Omit labels to collect rankings and latency for later review.

A/B scores use the first k distinct retrieved identities in rank order and count each distinct relevant identity once. The search still requests k candidates, so repeated chunks can yield fewer than k distinct media. The result row retains the ranked chunk IDs, metadata, text and scores in retrieval or reranker order. A judged miss scores zero. A query without labels has no quality scores and contributes only to operational measurements. Each arm reports its `judged_query_count`. The embeddings selection recipe reserves its review sample and leaves quality recommendations unavailable until there are judged results. Independently supplied retrieval judgments can also provide support, including genuine zero scores.

## Key Capabilities
- Multiple arms: each defined by `provider`, `model`, optional `dimensions`.
- Corpus selection: list of media IDs from the user’s Media DB.
- Chunking: method, size, overlap, optional language.
- Retrieval:
  - Vector-only (recommended for “pure embeddings” comparisons)
  - Hybrid searches the selected Media corpus with the arm's collection, provider, model and requested output dimensions. `hybrid_alpha` is the vector weight in reciprocal rank fusion. Zero runs lexical search only, one runs vector search only, and an omitted or null value uses 0.7. Frozen live answer-quality recipes record the effective weight in their retrieval preset hash.
  - Optional reranking layer in vector mode (FlashRank by default)
- Metrics: Recall@k, MRR, nDCG, Hit@k; latency p50/p95/mean.
- Significance: pairwise sign-test p-values over per-query metrics.
- Exports: JSON/CSV including detailed per-query diagnostics.
- Background jobs: runs asynchronously with SSE progress stream.

## Data Model
- `embedding_abtests` - test config, status, aggregate stats, notes
- `embedding_abtest_arms` - arm config, hashes, per-arm collection name, stats, metadata
- `embedding_abtest_queries` - query text, optional ground truth IDs
- `embedding_abtest_results` - per-query/per-arm ranked IDs, metrics, latency
  - Vector results store the original retrieval similarity in `scores` (one minus the collection distance). Every per-hit array follows the returned ranking, including when the reranker returns a subset. `rerank_scores` carries the applied scores and `ranked_distances` their complements. A reranker failure keeps the original order and scores. Disabled reranking leaves `rerank_scores` null.

## API
- `POST /api/v1/evaluations/embeddings/abtest`
  - Body: `EmbeddingsABTestCreateRequest { name, config, run_immediately? }`
  - Returns: `{ test_id, status: 'created' }`
- `POST /api/v1/evaluations/embeddings/abtest/{test_id}/run` (admin-only by default)

Idempotency:
- Supply `Idempotency-Key` to `POST /embeddings/abtest` to avoid creating duplicate tests when retrying.
- `POST /embeddings/abtest/{test_id}/run` also accepts `Idempotency-Key`; repeated calls with the same key return the current running status without enqueuing an additional job.
  - Launches background job; returns `{ test_id, status: 'running' }`
- `DELETE /api/v1/evaluations/embeddings/abtest/{test_id}` accepts an optional `Idempotency-Key`. While the receipt is retained, the same owner, key and test return the original deletion response with `X-Idempotent-Replay: true`. Reusing that key for a different test returns HTTP 409. A new request for a missing test returns HTTP 404. If a collection release fails, the original request can retry with its key.
- `GET /api/v1/evaluations/embeddings/abtest/{test_id}`
  - Returns status + summary with per-arm metrics, latency, and doc/chunk counts.
- `GET /api/v1/evaluations/embeddings/abtest/{test_id}/results?page=&page_size=`
  - Returns summary + paginated result rows.
- `GET /api/v1/evaluations/embeddings/abtest/{test_id}/significance?metric=ndcg`
  - Returns pairwise p-values across arms.
- `GET /api/v1/evaluations/embeddings/abtest/{test_id}/export?format=json|csv` (admin-only)
  - Returns full results (CSV includes `metrics_json`).
- `GET /api/v1/evaluations/embeddings/abtest/{test_id}/events` (SSE)
  - Streams JSON updates `{ type: 'status', status, stats: { progress: { phase } , aggregates? } }`.

## Persistence Backend
- Default (SQLite): SQLAlchemy repository (`embeddings_abtest_repository.py`) uses `create_all` at startup; no separate migration framework yet.
- Postgres: falls back to the legacy Evaluations DB adapter (schema created by the main evaluations DB init).
- Override with `EVALS_ABTEST_PERSISTENCE` (supported values: `sqlalchemy`, `repo`; any other value forces legacy mode).

## Config Schema (simplified)
```json
{
  "arms": [
    { "provider": "openai", "model": "text-embedding-3-small" },
    { "provider": "huggingface", "model": "sentence-transformers/all-MiniLM-L6-v2" }
  ],
  "media_ids": [101, 102, 103],
  "chunking": { "method": "words", "size": 1000, "overlap": 200, "language": "en" },
  "retrieval": {
    "k": 10,
    "search_mode": "vector",
    "hybrid_alpha": 0.7,
    "re_ranker": { "provider": "flashrank", "model": "default" },
    "apply_reranker": false
  },
  "queries": [ { "text": "what is the title?", "expected_ids": [101] } ],
  "metric_level": "media",
  "reuse_existing": true,
  "cleanup_policy": { "on_complete": false }
}
```

## Reranking
- Vector-only path can apply an optional reranker:
  - Strategy mapping (simple heuristics):
    - `flashrank` → FLASHRANK (default)
    - Cross-encoder cues (provider or model contains one of): `cross_encoder`, `cross-encoder`, `crossencoder`, `mono`, `monot5`, `t5`, `ms-marco`, `msmarco`, `bge-reranker`, `gte-reranker`, `reranker`, `re-rank`, `rerank`, `cohere`, `voyage`, `nv-rerank` → CROSS_ENCODER
    - LLM cues (provider or model contains): `llm`, `gpt`, `claude`, `sonnet`, `haiku`, `mistral`, `mixtral`, `gemini`, `qwen`, `command` → LLM_SCORING
    - `diversity` or `mmr` → DIVERSITY
    - `hybrid` or `multi` → HYBRID
  - The config’s `re_ranker.model` is passed into `RerankingConfig.model_name`.

## Recommendations
- For “pure embeddings” comparisons set `search_mode="vector"` for all arms.
- For hybrid comparisons, keep `hybrid_alpha` identical across arms and runs.
- L2-normalize vectors when comparing across providers; Chroma should use cosine distance.

## SSE Client Examples
- JS EventSource: see `Docs/Examples/ABTest_SSE_Client.md`.
- Python: `Helper_Scripts/Examples/abtest_sse_client.py`.

## Admin/Heavy Runs
- Admin gating defaults to ON for heavy runs. Override with env `EVALS_HEAVY_ADMIN_ONLY=false` if needed.

## Governance (Allowlists + Quotas)
- A/B arms respect the embedding allowlists (`ALLOWED_EMBEDDING_PROVIDERS`, `ALLOWED_EMBEDDING_MODELS`) when policy enforcement is enabled (`EMBEDDINGS_ENFORCE_POLICY`, optional `EMBEDDINGS_ENFORCE_POLICY_STRICT`).
- Quotas can be enforced with:
  - `EVALS_ABTEST_MAX_ARMS`
  - `EVALS_ABTEST_MAX_QUERIES`
  - `EVALS_ABTEST_MAX_MEDIA_IDS`
- Allowlist violations return HTTP 403; quota violations return HTTP 429. Worker runs fail fast with a non-retryable policy error.

## Storage & Audit
- New arms use the collection name `user_{user_id}_abtest_{test_id}_arm_{i}`. Rebuilding an arm can add a generation suffix so experiments using its previous vectors can keep searching them.
- Collection metadata includes `embedding_model`, `embedding_provider`, `embedding_dim`, and when applicable, `hf_revision` or `onnx_sha`.
- With `reuse_existing`, experiments created by the same actor can share one collection. The stored arm's `collection_name` identifies its current vectors. Historical `shared_collection` and `shared_origin_test_id` metadata describe reuse.
- `cleanup_policy.on_complete` releases an experiment's collection references after scoring. `ttl_hours` schedules the same operation for later. Both clear the arm's collection name and retain the scores, query history, status and idempotency records. The last referencing arm releases the physical collection. An explicit DELETE also removes the experiment and its replay keys.
- Collection publication and final deletion serialize with other reference changes for that owner. Each successful release commits before cleanup advances to the next arm. A failed deletion retains its reference and the experiment history for retry. Immediate cleanup requests a cleanup job on failure, and an operator can retry an explicit DELETE after storage recovers. If a process exits between vector deletion and database commit, a new borrower verifies the collection still exists before claiming it. Repeating cleanup clears a reference whose bytes are already gone.

## Exports

During a queued run, each successful arm/query measurement is saved once for that job. Redelivery resumes the missing pairs. Concurrent deliveries keep the first saved observation, including its latency and ranked evidence. A retrieval failure identifies the arm and query and follows the job retry policy. A successful empty ranking is a measured zero.

A new job records a separate run. Its summary and significance calculation use that run's saved observations. A late delivery from an earlier run can finish missing pairs while the current run keeps ownership of the public status. Exports retain results from all runs, including rows written before execution tracking. Historical results with equal creation times are ordered by result ID.

- CSV export includes: `result_id, arm_id, query_id, ranked_ids, latency_ms, metrics_json`.
- JSON export returns the full rows, including diagnostics arrays.

## Embedding recipe recommendations

The retrieval recipe calculates its recommendation slots from every persisted query result for each arm. A run with two arms and 600 queries contributes 600 results to each candidate, including results beyond the first 1,000 rows.
