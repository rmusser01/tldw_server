# Claims_Extraction

Claims_Extraction extracts, parses, stores, clusters, reviews, monitors, and
verifies factual claims from generated answers and ingested content. It also
supports RAG streaming overlays so clients can see claim support/refutation
signals and evidence while an answer is being produced.

## Start Here

- Engine: `claims_engine.py`.
- Service/API persistence helpers: `claims_service.py`, `claims_utils.py`,
  `ingestion_claims.py`, and `claims_rebuild_service.py`.
- Parsing and validation: `output_parser.py`, `prompt_validation.py`,
  `span_alignment.py`, and `runtime_config.py`.
- Review/monitoring/clustering: `review_assignment.py`, `monitoring.py`,
  `claims_clustering.py`, `claims_embeddings.py`, and `claims_notifications.py`.
- API endpoint and schemas: `app/api/v1/endpoints/claims.py` and
  `app/api/v1/schemas/claims_schemas.py` (the FVA result models are defined in this package's `claims_schemas.py`; the api module re-exports them).
- Tests: `tests/Claims/`.

## Responsibilities

- Extract claims with LLM-backed, heuristic, or configured extractor paths.
- Parse model output defensively, including fenced JSON and strict-parse modes.
- Verify claims against retrieved evidence, numeric/date heuristics, optional
  NLI/LLM judge paths, and citation offsets.
- Persist claims into Media DB claim tables and maintain FTS/rebuild health.
- Support clustering, review assignment, dashboard metrics, alert digests, and
  webhook/notification delivery.

## Verification outcomes

Retrieval similarity selects documents for verification. The highest numeric source
authority is returned as metadata. A supported or refuted verdict requires a directional
judgment meeting the requested confidence threshold or a deterministic check such as
a literal quotation or a numeric mismatch. Hybrid verification accepts a confident
local neutral result when no source supplies a confident directional result. It can
use the remote judge after a missing or low-confidence local prediction. A neutral,
unavailable or below-threshold final judgment returns `unverified` with the legacy
label `nei`. Document-only verification without evidence returns `citation_not_found`.

## Module Map

- `claims_engine.py` defines extractors, verifiers, and orchestration.
- `claims_service.py` provides API-facing service operations.
- `ingestion_claims.py` extracts claims during ingestion workflows.
- `claims_rebuild_service.py` rebuilds claim indexes and health state.
- `claims_embeddings.py` and `claims_clustering.py` support semantic grouping.
- `monitoring.py`, `claims_notifications.py`, and `verification_report.py`
  support reporting and alerting.
- `budget_guard.py` limits expensive claim work.

## How It Connects

- RAG streaming emits claim overlay events from `rag_unified.py`.
- Media DB owns persisted claims, FTS, clusters, and review records.
- Watchlists and monitoring can deliver claim alert notifications.
- Notification list and digest pages show the newest visible workspace notifications first. Higher IDs come first when timestamps tie. Reviewers see notifications addressed to them or to one of their review groups. Platform administrators can see every notification in the selected workspace. Digest counts and acknowledgments cover the returned page.
- Embeddings/Chroma support semantic claim clustering and refresh flows.

## Scheduled rebuilds

Each interval queues up to 25 eligible media items for the configured default user.
The scan advances by media ID and wraps after its last page. Restarting the
scheduler starts a fresh sweep. A scheduled scan skips items already queued or
running in the same process. An explicit rebuild can still request a follow-up
pass during extraction.

The service persists one health snapshot per accepted scheduled batch. Workers
also flush health on failure, when the queue drains, and on exit. Configure
`CLAIMS_MONITORING_SYSTEM_USER_ID` with a positive user ID for persisted health.

## Provider execution

APS extraction admits each sentence window against the shared provider pool,
provider health and job budget. Each dispatched window has its own usage row.
Windows run in source order and extraction stops once the requested claims are
available. A denied window keeps earlier propositions. When a pass yields no
propositions, the engine uses local proposition heuristics.

Cancelling extraction or verification stops subsequent windows, queued claims
and fallback work. An already running synchronous provider retains its permit
until it exits. The engine accounts for its actual outcome before propagating
cancellation. An adapter that itself cancels produces a usage row with status
499 and contributes no provider-health sample.

## Webhook retries

Alerts and review notifications share the POST policy in `claims_webhook.py`.
Each delivery makes up to five attempts with a five-second timeout per attempt.
Timeouts, transient connection errors, HTTP 408, 425, 429 and 5xx responses
can trigger another attempt. Other HTTP failures, DNS and TLS failures,
invalid URLs and egress denials end the delivery immediately.

The four waits use [ADR-051](../../../../Docs/ADR/051-retry-backoff-schedules.md)
decorrelated jitter or a positive `Retry-After`, capped at 5, 15, 45 and 120
seconds respectively. Each sender records its own attempt metrics. Alerts also
record a `webhook_delivery` monitoring event per attempt. Jobs can still retry a
failed delivery separately under the configured job policy.

## Extension Points

- Add extractors through the extractor registry/catalog and cover strict parsing
  plus fallback behavior in tests.
- Add verifiers by keeping evidence selection, label semantics, and confidence
  outputs explicit.
- Add dashboards or alerts through service/query helpers rather than embedding
  direct SQL in endpoint handlers.

## Testing

- Engine and parsing: `tests/Claims/test_claims_engine_modes.py`,
  `tests/Claims/test_claims_output_parser.py`, and
  `tests/Claims/test_claims_prompt_validation.py`.
- API/service/persistence: `tests/Claims/test_claims_endpoints_api.py`,
  `tests/Claims/test_claims_service_backend_selection.py`, and
  `tests/Claims/test_claims_utils_persistence.py`.
- Rebuild/monitoring/review: `tests/Claims/test_claims_rebuild_service_failure.py`,
  `tests/Claims/test_claims_monitoring_api.py`, and
  `tests/Claims/test_claims_review_api.py`.
- Clustering/embeddings: `tests/Claims/test_claims_clustering_embeddings.py`
  and `tests/Claims/test_claim_embeddings_chroma.py`.

## Gotchas

- Citation offsets are best-effort and sensitive to text normalization. Keep span
  alignment tests close to parser changes.
- Strict-parse mode should fail loudly for malformed model output; fallback mode
  should remain useful without hiding parser defects in tests.

### Streamed RAG claim overlays

`POST /api/v1/rag/search/stream` accepts `enable_claims`, `claim_extractor`,
`claim_verifier`, the confidence threshold and the normal evidence/concurrency
settings. Its optional claims calls use the claims provider/model and the
request owner's credential runtime. Credentials are resolved on the first admitted
gateway call. Local-only extraction and verification can run when the cloud
provider is unavailable. One response shares one claims job budget,
including APS windows. Provider accounting records the actual gateway calls.

The stream considers the newest two sentence fragments after more than 200
new characters and at least 0.4 seconds since its last submission. A delimiter
is a period, exclamation mark or question mark followed by whitespace. Each
fragment retains its last 4,096 Unicode code points. A long unfinished first
sentence becomes eligible after its first delimiter. Answer deltas retain
their original content. While one overlay is running, the latest eligible
tail replaces queued work. At EOF the stream allows 0.4 seconds for the final
overlay and reports `claims_timeout` when that opportunity expires.
Unavailable judgments remain unverified. The response releases credentials
after any admitted provider work and its usage marking settle.

### Source visibility

Ordinary claim search, detail, lists and review queues require both an active claim and a source outside Trash. Restoring the source makes its active claims visible again, with the same IDs and review state. Cluster member lists, evidence and member counts follow the same rule. An ordinary cluster response hides the copied canonical label and representative ID while the representative is hidden. Labels with no representative and historical review records retain their own lifecycle.

An explicit `include_deleted=true` on a supported Claims endpoint includes historical rows within the caller's existing scope. PostgreSQL row-level security still applies to a soft-deleted source. A physical media purge removes the source and its claims. Search always operates on active sources, including its substring fallback.
