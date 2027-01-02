# Architecture Decision Records

Architecture Decision Records (ADRs) capture durable architecture decisions for `tldw_server`: what was decided, why, what alternatives were considered, and what tradeoffs were accepted.

Module docs, design specs, and plans describe how things work. ADRs explain why important architecture rules exist.

## Workflow

1. Search existing ADRs before creating a new one.
2. Create a Backlog.md task or use the task already associated with the work.
3. Use `000-template.md`.
4. Use the next sequential number.
5. Record one decision per ADR.
6. Write ADRs at decision time whenever possible.
7. If backfilling, keep `Status: Accepted` for still-governing decisions and set `Backfilled from:` to the source path.
8. Do not rewrite accepted ADR rationale. To change a decision, create a new ADR and mark the old one `Superseded by ADR-{N}`.

## Status Rules

- `Proposed`: drafted for review but not yet accepted.
- `Accepted`: current governing decision.
- `Superseded by ADR-{N}`: no longer governing because a newer ADR replaced it.
- Backfill is metadata, not status. Backfilled still-governing decisions use `Status: Accepted` plus `Backfilled from: <source>`.

## ADR Required When

An ADR is required when a decision creates or changes a durable rule for module boundaries, public API shape, persistence, security, worker ownership, provider integration, WebUI/extension conventions, major dependencies, or repository workflow gates.

Small bug fixes, local implementation details, product copy, temporary experiments, and test-only changes usually do not need ADRs unless they create durable policy.

## Index

The proposed decision for Sync conflict recovery reserves the request and its journal identities before product projection. [ADR-294](294-sync-conflict-resolution-journal-reservations.md)

The proposed decision for single-user Docker credential persistence and rotation is [ADR-159](159-container-single-user-bootstrap-state.md).

The proposed persona robustness recipe contract covers admission, trace identity and supervised results. [ADR-134](134-persona-recipe-admission-and-reporting.md)

The proposed setup provisioning contract covers operation-specific polling and interrupted installs. [ADR-295](295-setup-provisioning-operation-receipts.md)

| ADR | Status | Decision |
| --- | --- | --- |
| [ADR-001](001-adr-workflow-and-governance.md) | Accepted | Adopt `Docs/ADR/` as the canonical ADR workflow. |
| [ADR-002](002-backlog-md-task-tracking.md) | Accepted | Require Backlog.md tasks for repo-changing work. |
| [ADR-003](003-jobs-vs-scheduler-default.md) | Accepted | Use Jobs by default for new user-visible work and Scheduler for internal dependency orchestration. |
| [ADR-004](004-ai-generated-pr-change-summary-gate.md) | Accepted | Require human-written change summaries for materially AI-authored PRs. |
| [ADR-005](005-bandit-touched-scope-security-gate.md) | Superseded by ADR-006 | Run Bandit on touched Python/code scope before completion. |
| [ADR-006](006-bandit-report-path-portability.md) | Accepted | Keep the Bandit touched-scope gate but require portable report output paths. |
| [ADR-007](007-research-workspace-canonical-first-slice-shell.md) | Accepted | Use `ResearchWorkspace` as the canonical first-slice workspace shell while preserving specialized routes. |
| [ADR-008](008-workspace-split-key-persistence-and-indexeddb-offload.md) | Superseded by ADR-145 | Use split localStorage workspace persistence with optional IndexedDB offload for heavy payloads. |
| [ADR-009](009-quick-chat-docs-assistant-modes.md) | Accepted | Keep Quick Chat split into `Chat`, `Docs Q&A`, and `Browse Guides` modes. |
| [ADR-010](010-sandbox-vz-runtime-ownership.md) | Accepted | Keep `vz_linux` as a repo-owned sandbox runtime path instead of requiring Apple `container`. |
| [ADR-011](011-audio-api-semantics.md) | Accepted | Use centralized Audio API auth, model-first TTS routing, structured streaming errors, and non-streaming-only download links. |
| [ADR-012](012-evaluations-resource-id-prefixes.md) | Accepted | Use OpenAI-style type-prefixed IDs for primary Evaluations API resources. |
| [ADR-013](013-evaluations-deletion-lifecycle.md) | Accepted | Use soft deletes for evaluation definitions and hard deletes for datasets. |
| [ADR-014](014-evaluations-openai-compatible-schemas.md) | Accepted | Use separate request and response schemas with OpenAI-compatible response conventions. |
| [ADR-015](015-evaluations-existing-evaluator-integration.md) | Accepted | Wrap existing evaluator modules instead of rewriting evaluator logic inside the API runner or endpoints. |
| [ADR-016](016-acp-session-and-orchestration-persistence.md) | Accepted | Persist ACP shared operational state in `Databases/acp_sessions.db` and user orchestration state in per-user `orchestration.db` files. |
| [ADR-017](017-scoped-org-team-rbac-core-semantics.md) | Accepted | Use feature-flagged scoped Org/Team RBAC overlays with `require_active` default scope and denylist-filtered grants. |
| [ADR-018](018-resource-governance-endpoint-policy-and-route-map.md) | Accepted | Use claim-first new-endpoint authorization with explicit Resource Governor applicability decisions, route-map ownership, DB/file route-map merge semantics, and request-ingress missing-policy denial. |
| [ADR-019](019-security-request-edge-middleware.md) | Accepted | Own request-edge Security middleware in the Security module with path-scoped setup/docs/API behavior, always-installed request IDs and drain gate, and production-default security headers. |
| [ADR-020](020-db-management-per-user-paths-and-content-backend.md) | Accepted | Use `DatabasePaths` for per-user database paths, SQLite as the default content mode, and explicit PostgreSQL content mode with startup validation. |
| [ADR-021](021-services-lifecycle-startup-and-shutdown.md) | Accepted | Use focused Services lifespan orchestration with lifecycle worker session ownership, cooperative stop-event workers, staged shutdown, and bounded timeout/cancel fallback. |
| [ADR-022](022-embeddings-api-and-media-pipeline.md) | Accepted | Use OpenAI-compatible Embeddings API safeguards, bounded provider routing, endpoint reliability controls, and Jobs-root/Redis-stage media pipeline ownership. |
| [ADR-023](023-data-tables-backend-storage-jobs-and-exports.md) | Accepted | Use Media DB-owned Data Tables state, Jobs-backed generation/regeneration, bounded source snapshots, UUID table APIs, and server-side exports. |
| [ADR-024](024-deepseek-ocr-local-transformers-backend.md) | Accepted | Support DeepSeek OCR as a local Transformers-only backend with explicit dependency gates, temporary output by default, and security caveats for `trust_remote_code=True`. |
| [ADR-025](025-llm-provider-adapter-routing-and-overrides.md) | Accepted | Use the LLM provider adapter registry boundary with OpenAI-compatible normalization, trusted allowlisted `base_url` overrides, and local endpoint URL override rejection. Amended (TASK-13950.13): `core/LLM_Calls/gateway.py` is the one provider-call entrypoint and policy hook. |
| [ADR-026](026-security-outbound-egress-and-ssrf-policy.md) | Accepted | Require outbound integrations to use Security egress helpers for untrusted URLs, with central scheme, host, port, allow/deny, profile, tenant, DNS, and private-address checks. |
| [ADR-027](027-security-aes-gcm-json-envelope-helpers.md) | Accepted | Use Security AES-GCM JSON envelope helpers as the shared primitive for configured encrypted structured-metadata persistence and key-rotation paths. |
| [ADR-028](028-security-restricted-legacy-pickle-compatibility.md) | Accepted | Use Security restricted pickle helpers only for explicitly gated legacy compatibility paths, not as a general-purpose serialization format. |
| [ADR-029](029-tldw-frontend-static-pypi-bundle.md) | Proposed | Allow a guarded static `tldw-frontend` export in `tldw-server` PyPI releases while forbidding source, cache, standalone, model, database, and admin UI artifacts. |
| [ADR-030](030-configured-local-llm-egress-policy.md) | Accepted | Allow only an exact server-configured local LLM origin through scoped checked egress without weakening global SSRF defaults. |
| [ADR-031](031-notes-capability-sync-domains.md) | Accepted | Use versioned Sync v2 domains for mutable Notes capabilities, with lossless core-note payloads and base-aware restore intent. |
| [ADR-032](032-mcp-unified-multi-revision-stdio-protocol.md) | Superseded by ADR-033 | Original strict multi-revision stdio decision; replaced after public-contract hardening. |
| [ADR-033](033-mcp-unified-stdio-contract-hardening.md) | Accepted | Harden the reusable stdio API for arbitrary JSON outputs, typed IDs, bounded pagination/results, safe errors, and portable streams. |
| [ADR-034](034-durable-server-origin-sync-mutation-batches.md) | Accepted | Persist complete server-origin Sync mutation plans atomically, then materialize them in ordered, resumable steps. |
| [ADR-035](035-canonical-folder-link-suppression-preserves-source-provenance.md) | Accepted | Materialize canonical folder-link tombstones with local suppressions while preserving source-ingestion provenance. |
| [ADR-036](036-web-clipper-external-identity-mapping.md) | Accepted | Map owner-scoped public Web Clipper IDs to separate canonical Notes UUIDs and migrate legacy mappings safely. |
| [ADR-037](037-canonical-notes-link-sync-and-derived-graph-projections.md) | Accepted | Synchronize explicit manual note links while keeping wikilinks, backlinks, orphan state, and graph summaries deterministic local projections. |
| [ADR-038](038-canonical-notes-attachment-registry-and-blob-lifecycle.md) | Accepted | Give Notes attachments stable product identity while reusing the shared Sync blob lifecycle. |
| [ADR-039](039-canonical-notes-task-sync-and-derived-checklist-projections.md) | Accepted | Synchronize mutable Notes tasks and immutable activity while keeping Markdown checklists and read state derived. |
| [ADR-040](040-synchronized-moodboards-and-studio-authority.md) | Accepted | Synchronize moodboards, explicit placements, and accepted Studio sidecars while retaining existing product authority and derived smart matches. |
| [ADR-041](041-scheduled-agent-execution-feasibility.md) | Accepted | Keep Scheduled Agent execution fail-closed until exact deployment certification and the separate execution stack are both ready. |
| [ADR-042](042-browser-transport-admission-and-attestation.md) | Accepted | Admit browser retrieval only through URL-guarded single-user compatibility or a complete governed-transport attestation. |
| [ADR-043](043-managed-llamacpp-manual-slot-snapshots.md) | Accepted | Keep managed llama.cpp slot snapshots admin-only, opt-in, and owned by the active supervisor with durable operation receipts. |
| [ADR-044](044-cookie-session-governance-owner-preflight.md) | Accepted | Resolve canonical cookie-session owners before ingress quotas only when policy scopes cannot admit anonymous requests. |
| [ADR-045](045-persona-live-pending-plan-handoff.md) | Accepted | Project the latest active owned pending Persona plan through authenticated session detail for explicit full Live review. |
| [ADR-046](046-persona-live-conversation-and-voice-runtime.md) | Accepted | Reuse authenticated Chat admission for Live conversation and require owned runtime preparation before voice capture. |
| [ADR-047](047-per-user-audio-preset-ownership.md) | Accepted | Store reusable TTS/STT presets as authenticated per-user Audio API state in Media DB, separate from speech outputs and history. |
| [ADR-048](048-sync-blob-upload-expiry-as-a-read-time-predicate.md) | Accepted | Judge Sync blob upload-session expiry by comparing expires_at at read time rather than transitioning rows to an expired status. |
| [ADR-049](049-chat-history-selection-ownership.md) | Accepted | Bind chat continuation to owner-validated history selection and give local copies independent identity and assets. |
| [ADR-050](050-native-chat-fork-storage-lifecycle.md) | Accepted | Retain owner-bound native fork receipts independently of child chats and fence closing workspaces. |
| [ADR-051](051-retry-backoff-schedules.md) | Accepted | Outbound HTTP retries use decorrelated jitter; in-process contention retries use short capped exponential. |
| [ADR-052](052-mcp-admin-claims.md) | Accepted | One MCP admin predicate, deliberately narrower on permissions; addendum: the `admin` permission is the service-account admin grant, honoured everywhere in AuthNZ. |
| [ADR-053](053-rag-cross-source-fusion.md) | Accepted | Multi-source RAG results are ordered by reciprocal rank fusion rescaled to (0,1]; single-source retrieval is unchanged. |
| [ADR-054](054-chatops-shared-shell.md) | Accepted | Discord and Slack share one ChatOps shell under api/v1/utils/chatops/; only the signature algorithm and command parser stay per-protocol. |
| [ADR-055](055-prompt-studio-db-single-implementation.md) | Accepted | One backend-neutral Prompt Studio DB implementation, moved aggregate by aggregate behind a parity harness. |
| [ADR-056](056-resource-governor-safety-net.md) | Accepted | Resource Governor ingress is a per-entity safety net: one policy resolver (path, then tag, then a catch-all default), the validated principal (never the proxy) is charged, `global` buckets survive only for email-sending auth endpoints, no configuration can produce a permanent 429, and one switch disables enforcement everywhere. Amended in part by [ADR-076](076-per-user-concurrency-quotas.md): `RG_ENABLED` no longer covers per-user media and audio concurrency. |
| [ADR-057](057-workspace-chat-strict-startup-receipts.md) | Proposed | Retain bounded owner-bound strict Workspace startup receipts with atomic acceptance and permanent binding invalidation. |
| [ADR-058](058-jobs-completion-row-identity.md) | Accepted | Bind Jobs completion and bookkeeping to locked row identity with optional caller UUID preconditions. |
| [ADR-059](059-backlog-py-task-editor-cutover.md) | Accepted | Create and edit backlog task files only with backlog-py, not the Node Backlog.md CLI or MCP; ADR-002's task requirement is unchanged. |
| [ADR-060](060-embeddings-durable-workflow-foundation.md) | Accepted | Build a dormant Jobs-rooted Embeddings durability foundation with owner-scoped state, pinned generations, exact operation proofs, and separate execution/recovery authority. |
| [ADR-063](063-in-repo-merge-queue.md) | Proposed | PRs merge into dev one at a time through an in-repo queue: only the armed PR at the front is rebased and re-tested; switched by the MERGE_QUEUE variable and shipped off. |
| [ADR-064](064-usage-quotas-per-user-limits.md) | Accepted | Usage quotas are per-user UserProfiles `limits.*` values, off by default (`USAGE_QUOTAS_ENABLED`), resolved from the user's own value, then the most generous team value, then the most generous org value; none is set by default. Amended in part by [ADR-076](076-per-user-concurrency-quotas.md): synchronous concurrency is now a usage quota; and by [ADR-083](083-llm-quotas-skip-calls-on-the-users-own-key.md): the LLM limits do not count a call on the user's own provider key. |
| [ADR-065](065-independent-notes-knowledge-provenance.md) | Accepted | Preserve Knowledge provenance as an owner-scoped independent Notes/Sync capability, separate from editable Markdown. |
| [ADR-066](066-explicit-web-capture-and-refresh-snapshots.md) | Accepted | Require explicit accepted public-web capture and fresh refresh snapshots through existing WebClipper and canonical Media versions, retaining prior evidence. |
| [ADR-067](067-llm-calls-accounted-in-provider-base-class.md) | Accepted | LLM chat calls are accounted in `ChatProvider.__init_subclass__`: each provider's own `chat`, `achat`, `stream` and `astream` record one `llm_usage_log` row for the user the call is for. |
| [ADR-068](068-native-completion-capture-capability.md) | Proposed | Discover selected native completion persistence ownership through an opt-in on the original scoped H1 capture, retaining primary admission gates and legacy response compatibility. |
| [ADR-069](069-frontend-api-contract-package.md) | Proposed | One neutral workspace package (`@tldw/api-types`) owns the frontend API contract artifacts (generation script, committed fingerprint and path union, gitignored rich schema); `ClientPath` is derived from the generated paths, and no second contract source may be introduced. |
| [ADR-070](070-native-chat-retained-byte-quota-authority.md) | Proposed | Reserve native retained bytes in existing AuthNZ authority; keep legacy counters separate and report fresh aggregate usage once. |
| [ADR-071](071-conversation-source-incarnation.md) | Proposed | Bind original conversation records to server-issued incarnation, independently of reused IDs, reset counters and Sync journals. |
| [ADR-075](075-native-messages-and-mcp-tools-use-the-provider-recorder.md) | Accepted | A provider call no `ChatProvider` method makes (the Messages API native path) records through the provider recorder's public wrappers, and an MCP tool's LLM calls are recorded for its caller even under a caller that records itself. |
| [ADR-076](076-per-user-concurrency-quotas.md) | Accepted | Per-user synchronous concurrency (media ingest, audio streams, direct transcription) is a `limits.*` usage quota held as one Resource Governor lease per request; the request carries its own limit, the lease store follows `RG_BACKEND`, and `RG_ENABLED` does not turn it off. Amended in part by [ADR-078](078-concurrency-leases-count-per-worker-while-redis-is-unreachable.md): while Redis is unreachable, a lease is counted per worker instead of admitted without one. |
| [ADR-077](077-selected-existing-input-chat-regeneration.md) | Proposed | Settle an assistant reply against a selected existing chat question while retaining owner-bound capture and recovery. |
| [ADR-078](078-concurrency-leases-count-per-worker-while-redis-is-unreachable.md) | Accepted | The Resource Governor's Redis backend answers redis-py's `RedisError` by its fail mode, so while Redis is unreachable a per-user concurrency lease is counted in the worker that holds it, and a lease script Redis cannot run falls back to counting in Python. Amended in part by [ADR-081](081-resource-governor-stops-calling-an-unreachable-redis-for-a-cooldown.md): once a command and a PING both fail, the fail mode applies for a cooldown, and under `fail_closed` for up to about 75 s after Redis returns. |
| [ADR-079](079-explicit-postgresql-database-recovery-scope.md) | Proposed | Require explicit global scope, platform admission and overwrite confirmation for PostgreSQL database recovery covering all users and Jobs. |
| [ADR-080](080-chacha-postgres-checkouts-owned-by-entry-points.md) | Accepted | On PostgreSQL each non-HTTP unit of work (a WebSocket step or persona call, a job owner or cancel action, a background pass) owns its ChaCha checkouts through `chacha_operation` or `@owns_chacha_checkouts`, not centrally in `WorkerSDK`; ChaCha transactions never run concurrently inside one operation; the thread-local fallback is returned on thread exit, a dropped handle's only at cyclic GC and after its thread exits, and `close_all_connections()` never closes the shared content pool. |
| [ADR-081](081-resource-governor-stops-calling-an-unreachable-redis-for-a-cooldown.md) | Accepted | Once a Redis command and a PING right after it both fail, the Resource Governor's Redis backend stops calling Redis for `RG_REDIS_UNREACHABLE_COOLDOWN_SEC` (10 s by default, `0` off) and answers by its fail mode, then probes with one command at a time. |
| [ADR-082](082-jobs-completion-persistence-boundary.md) | Accepted | Put single-job completion persistence in DB_Management on the facade's existing transaction/RLS context, retaining facade policy and post-commit observers. |
| [ADR-083](083-llm-quotas-skip-calls-on-the-users-own-key.md) | Accepted | A call on the user's own key for a provider that bills that key is recorded with `credential_source = 'user'` and its real tokens and cost, but the per-user LLM limits and the hosted plan's LLM tokens neither count nor check it; `/chat/completions` and the Messages API admit an over-limit user whose provider resolves to their own key. Amended (TASK-13959): the other hosts a vendor documents are its own, and a trusted caller's per-request `base_url` is classified like a configured one. |
| [ADR-084](084-backlog-task-ids-unique-checked-on-every-pr.md) | Accepted | Every backlog task file has its own id; `backend-required`'s change-detection job, which runs on every PR, fails a PR that leaves two task files with one id. |
| [ADR-085](085-authnz-membership-writer-transaction-and-version-ownership.md) | Accepted | Centralize runtime organization/team membership writes behind ordered locks, transaction-local authorization, and explicit profile-version ownership. |
| [ADR-086](086-authoritative-provider-credential-scope.md) | Proposed | Resolve bounded MCP provider credentials from exact authenticated scope, advance only on authoritative absence, and freeze endpoint settings. |
| [ADR-087](087-mcp-durable-provider-accounting.md) | Proposed | Reserve MCP provider exposure durably before dispatch and serialize conservative admission and settlement on explicit billing scope. |
| [ADR-088](088-mcp-certified-completion-lifecycle.md) | Proposed | Certify one bounded native-async completion path and retain ownership through cancellation, abandonment, and shutdown. |
| [ADR-094](094-jobs-resource-admission-and-domain-publication.md) | Accepted | Keep exclusive resource admission and monotonic authority in shared Jobs, with atomic output fences and replay receipts in domain storage. |
| [ADR-095](095-coordinated-chroma-sdk-storage-lifetimes.md) | Proposed | Coordinate validation and complete canonical Chroma SDK lifetimes in shared storage sessions; fail closed on unsupported or incomplete existing storage. |
| [ADR-096](096-tiered-development-and-release-ci.md) | Proposed | Run focused CI on dev PRs and require full same-commit qualification on main PRs and server publication. |
| [ADR-322](322-watchlist-schedule-generation-ownership.md) | Proposed | Fence recurring Watchlist runs by the attached schedule generation and retire only owner-proven scheduler rows. |
| [ADR-089](089-data-table-completion-before-publication.md) | Proposed | Complete exact-attempt Data Tables Jobs before replayable owner/version-guarded Media publication. |
| [ADR-090](090-configured-searx-egress-policy.md) | Accepted | Reuse exact server-configured origin scope for Searx while preserving ordinary URL capture policy. |
| [ADR-105](105-web-scraping-crawl-and-process-local-job-ownership.md) | Accepted | Separate crawl and bounded process-local job state behind injected canonical execution, preserving public outcomes and compatibility while deferring durable Jobs migration. |
| [ADR-091](091-bounded-durable-persona-session-transcripts.md) | Accepted | Retain bounded owned Persona turns across process restart without changing Chat or semantic-memory persistence. |
| [ADR-092](092-postgresql-skills-registry-owner-boundary.md) | Proposed | Scope the shared PostgreSQL Skill registry by checkout owner; preserve unowned legacy rows and ambiguous purge archives. |
| [ADR-093](093-postgresql-media-source-owner-identity.md) | Proposed | Scope shared PostgreSQL Media source identity by owner while preserving reserved clone URL recovery guarantees. |
| [ADR-098](098-advisory-ui-design-drift-reporting.md) | Proposed | Report UI token, color, radius, and layout drift across all four product UI roots without blocking builds or merges. |
| [ADR-099](099-per-user-session-cap.md) | Accepted | Cap live sessions per user; evict the least recently active, same install first; never refuse sign-in. |
| [ADR-100](100-document-workspace-chat-association.md) | Proposed | Store Document Workspace chat links with the owned native conversation and verify access through Media and Chat. |
| [ADR-101](101-research-workspace-data-tables.md) | Proposed | Bind a Workspace generation to one native Data Table and Jobs receipt, using the selected Server route. |
| [ADR-102](102-research-workspace-run-origin.md) | Proposed | Bind a native Run to an authenticated Workspace launch and commit its first phase intent atomically. |
| [ADR-103](103-quick-ingest-collection-plan-identity.md) | Proposed | Resume an authenticated Quick Ingest collection through durable draft and source identities. |
| [ADR-104](104-account-security-lock.md) | Accepted | Let a user lock their own account: all credentials refused (423) until an emailed link unlocks it; the previous address can take the account back for 7 days. |
| [ADR-106](106-dev-pr-sanity-only.md) | Proposed | Limit dev PRs to lightweight checks and run image builds and broader suites on the full CI routes. |
| [ADR-097](097-moderation-killable-stdlib-regex-execution.md) | Accepted | Execute Moderation runtime matching/redaction with stdlib `re` in a parent-supervised killable child and fail closed with sanitized admin incidents. |
| [ADR-107](107-chunker-execution-live-context-boundary.md) | Accepted | Delegate Chunker's three execution paths to an internal service with neutral helpers and a live context, without importing the facade or sibling pipelines. |
| [ADR-109](109-watchlists-partial-runs.md) | Proposed | A Watchlists run with both failing and usable sources ends `partial`, briefs on what was collected, and is never presented as success. |
| [ADR-110](110-embeddings-adapter-execution.md) | Proposed | Run default embeddings provider execution through the adapter registry (`aembed`), refuse unimplemented providers with 400, and keep one `create_embeddings_batch_async`. |
| [ADR-111](111-merge-queue-batching.md) | Proposed | The dev merge queue tests up to MERGE_QUEUE_BATCH_MAX armed PRs on one candidate and lands them with one never-forced fast-forward made by a GitHub App token (amends ADR-063's no-App-key rule); a red batch sends its members one at a time. |
| [ADR-112](112-file-artifact-export-cleanup-ownership.md) | Proposed | Retain owner-scoped cleanup references for retired temporary file exports until the filesystem result is known. |
| [ADR-113](113-revocable-recipient-share-library.md) | Accepted | Ordinary workspace and Chatbook imports create recipient library links that follow the owner's token lifetime. |
| [ADR-114](114-chat-document-storage-version.md) | Proposed | Install Chatbook document storage under its own version in the ChaCha schema registry. |
| [ADR-115](115-single-required-check.md) | Proposed | Report PR CI as one versioned required check from one orchestrator that runs the former gates as lanes; heavy E2E on dev runs nightly and for labeled PRs. |
| [ADR-116](116-watchlists-feed-auto-pause.md) | Proposed | A Watchlists feed that cannot be reached 10 times in a row is paused with a `paused` status; only such checks count, and resuming starts it clean. |
| [ADR-117](117-legacy-output-retention-recovery.md) | Proposed | Retain the owner’s original output row and requested effects until legacy manual or scheduled retention cleanup finishes. |
| [ADR-118](118-file-artifact-job-handoffs.md) | Proposed | Recover pending File Artifacts with a shared generation across Jobs, Collections publication and generated-file accounting. |
| [ADR-119](119-audio-pack-local-asset-verification.md) | Proposed | Resolve audio pack assets under operator-approved roots and bind their digest map into new v1 manifests. |
| [ADR-120](120-backend-aware-evaluations-persistence.md) | Accepted | Keep Evaluations persistence backend-aware with SQLite TEXT, PostgreSQL JSONB, and DB-owned JSON conversion for primary CRUD. |
| [ADR-121](121-workspace-tool-profile-admission.md) | Accepted | Resolve the current owned Workspace tool profile at dispatch as a narrowing constraint independent of saved Persona identity. |
| [ADR-122](122-local-hugging-face-model-publication.md) | Proposed | Publish complete local Hugging Face installations atomically, bind managed cache reuse to the full source, and preserve pre-existing operator files. |
| [ADR-123](123-media-embedding-publication.md) | Proposed | Publish complete per-media vector generations with ordered admissions and recoverable native Chroma replacements. |
| [ADR-124](124-research-run-output-retirement.md) | Proposed | Fence Research artifact writers and retain owner-scoped deletion receipts through physical output cleanup. |
| [ADR-125](125-watchlist-template-revisions.md) | Proposed | Commit Watchlist revisions by replacing one body-free index after staging immutable revision files. |
| [ADR-297](297-watchlist-run-output-version-allocation.md) | Proposed | Reserve one output version per manual Watchlist publication group within its owner and run. |
| [ADR-126](126-pdf-visual-detection-identity.md) | Proposed | Reconcile completed PDF detections by durable generated identity while preserving hand-authored visual records. |
| [ADR-127](127-audit-migration-delivery-receipts.md) | Proposed | Keep a fingerprint per delivered audit event ID so migration can reconcile backdated and reused source rows after destination retention. |
| [ADR-128](128-persona-live-session-transactions.md) | Proposed | Serialize Persona Live focus, creation claims and preference changes in the owner’s ChaCha transaction. |
| [ADR-129](129-archive-upload-snapshot-publication.md) | Proposed | Bind each upload to its own staged snapshot, retry its Jobs handoff and preserve source publication order. |
| [ADR-130](130-ingestion-source-attempt-and-sink-recovery.md) | Proposed | Fence source publications with the live Jobs lease and recover independent sink commits by their stored bindings. |
| [ADR-131](131-embedding-abtest-score-publication.md) | Proposed | Keep per-execution A/B measurements and publish status from the most recently admitted run. |
| [ADR-132](132-claim-edit-vector-reconciliation.md) | Proposed | Commit owner-scoped claim edit intent in Media DB and fence retryable publication to persistent Chroma. |
| [ADR-135](135-evaluations-execution-ownership.md) | Accepted | Keep core API runs with the in-process evaluation runner and queued recipe execution with Jobs, with Evaluations owning recipe records and reports. |
| [ADR-136](136-chat-macros-acp-history-only-restore.md) | Accepted | Stop ACP macro runtimes and restore retained owner-authorized history through durable operation receipts. |
| [ADR-137](137-webui-home-control-center-and-multi-persona-hub.md) | Accepted | Establish `/` as the asymmetric WebUI Home Control Center diverging from sidepanel layout, restore `/companion` as Companion Memory & Goals, decouple Home triage/personas from Personalization opt-in, and manage 1 Global Default + pinned Personas and a single floating shell Buddy from Home. |
| [ADR-138](138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) | Accepted | Establish Horizon 4 cross-layer rules with zero `ChaChaNotes_DB` schema drift: `D03` allow-listed `retained_thinking_v1` / fork-stripped `provider_continuation_v1`, public `ADR-050` H2 native fork with assets/snapshots/burned-receipt recovery, `C13` declared-fidelity full graph backup, Sync v2 `consent_revision` detach fencing + CAS message edits + manifest-gated handoff, exact citation verification disclosure, ephemeral-until-`save_copy` video + `video_tombstone_v1`, and `voice_speculative_turn_v1` (`0%` default) rollout-gated speculative voice promotion. |
| [ADR-139](139-chat-horizon-2-local-canvas-traces-and-voice-turn-contract.md) | Accepted | Persist Horizon 2 Canvas revision graphs, review annotations, and credential-scrubbed Safe/Full Semantic Traces in owner-scoped client Dexie (with `D4` non-synced disclosure and interactive Full confirmation), and add backward-compatible `turn_id` + rich context hydration to `/api/v1/audio/chat/stream`. |
| [ADR-140](140-chat-horizon-3-acp-d5-transport-execution-host-and-agent-workbench.md) | Accepted | Establish Horizon 3 cross-layer rules for `D5` 4-layer non-blocking ACP transport & attempt-fenced ownership, `D3` Browser Execution Host, `ADR-016` operational/orchestration persistence (zero `ChaChaNotes_DB` schema drift) + PG forced RLS on `workspace_*` tables, strict User-CLI/Diff-Undo/Worktree/Lesson-Skill authority separation, and WebUI `/chat/agent` + `/chat-workspace` consolidation into `/chat`. |
| [ADR-141](141-watchlists-cadence-ia-and-ecosystem-boundaries.md) | Accepted | Establish `/watchlists` 5-tab cadence IA (`Briefing`, `Updates`, `Alerts`, `Reports`, `Setup & Health`) with `"Flat tab bar"` operator toggle, unify Templates & recurring-synthesis ownership with `/collections`, remove the unmounted legacy `watchlist_alert_rules.py` router, and add server-backed overview, run-status, CSV-scoping, and WS `source_statuses` contracts. |
| [ADR-142](142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md) | Accepted | Establish `/notes` 4-concept organization model (Collections with Manual + Smart Rules), calm zero-click editor with Right Inspector rail, Dark-Paper Studio with Light Print Preview toggle, `/notes?view=tasks` scope, Rich bridge parity, and Sync-aware Permanent Delete / Empty Trash. |
| [ADR-143](143-media-library-ia-server-collections-and-multimodal-boundaries.md) | Accepted | Establish `/media` unified Inspector IA, server-backed Library Collections with `"Reading List"` rename and `/items` -> `/reading` redirect, removal of `/media` Notes toggle, PDF/EPUB Document Reader handoff, Range-capable media streaming + batch progress/filter contracts, and `/media?view=compare` consolidation. |
| [ADR-144](144-flashcards-study-ecosystem-ia-srs-and-lifecycle-boundaries.md) | Accepted | Establish `/flashcards` 4-tab IA (`Study \| Library \| Create \| Transfer`), distraction-free Active Review Focus Mode, default `Scope: All` workspace deck visibility, atomic single-step review undo, Suspend/Bury & leech recovery, FSRS-6 telemetry & leech/fuzz parity, Study Packs/Source Review/Deck lifecycle homes, ADR-083 BYOK parity, and cross-route study ecosystem boundaries. |
| [ADR-145](145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md) | Accepted | Establish `/research-workspace` calm 3-pane IA, ClaimsEngine verdict integrity & Strict/Fast workspace grounding mode, server-authoritative connected persistence with silent offline fallback (superseding ADR-008), Agent & Runtime submenu boundary, `default_self_hosted`/primary nav promotion gates, unified academic/Zotero discovery, and `/prototype-workspaces` retirement. |
| [ADR-146](146-document-workspace-reader-ia-pdf-geometry-and-study-boundaries.md) | Accepted | Establish `/document-workspace` reader-first IA (`Explore \| Read \| Tools`), Zen Mode (`Z`) & auto-collapsed nav rail, `+ Open ▾` Generate placement, optional PDF highlight geometry (`rects_json` + native highlight export), canonical Study/Quiz boundary, and cross-DB read-only All Highlights bridge. |
| [ADR-147](147-prompts-workspace-ia-canonical-library-sync-and-ecosystem-boundaries.md) | Accepted | Establish `/prompts` canonical `Prompts_DB` Personal Library sync with explicit Promote-to-Studio handoff, single unified composer collapsing Plain + Structured Builder (v1/v2) with integrated `PromptAssist`/`PromptDiff`, in-context Studio Settings drawer retiring `/settings/prompt-studio`, Gallery parity & mobile default, and durable boundaries across `/prompts`, `/settings/prompt`, `/chat`, `/skills`, `/characters`, and `/evaluations`. |
| [ADR-148](148-reviewed-outbound-destinations-and-privacy-modes.md) | Proposed | Require reviewed outbound destination and asset declarations, and qualify deployment-wide strict modes against enabled network boundaries. |
| [ADR-149](149-persona-video-packs-require-reviewed-raster-fallback.md) | Accepted | Require a reviewed raster and static fallback for each activated Persona video-pack revision. |
| [ADR-150](150-research-workspace-study-publication.md) | Proposed | Commit native Research Study records and their replay receipts in one authenticated Workspace transaction. |
| [ADR-151](151-webui-chat-workbench-consolidation-and-offline-shell.md) | Accepted | Establish WebUI `/chat` as a 3-zone adaptive workbench (1 Left Nav Rail + 1 Right Workbench Slot), retire `Casual / Pro` on `/chat`, fold `/chat/agent` and `/chat-workspace` into `/chat`, preserve offline self-hosted header/sidebar, and standardize Sidebar `Needs Attention` + `⌘K` multi-session switching. |
| [ADR-153](153-prompt-studio-reviewed-case-provenance.md) | Proposed | Save reviewed Studio cases with project-scoped version lineage and idempotent capture. |
| [ADR-154](154-prompt-studio-held-out-bootstrap-scoring.md) | Proposed | Freeze bootstrap training and evaluation cases and recommend revisions from paired held-out results. |
| [ADR-155](155-owner-scoped-scheduler-idempotency.md) | Proposed | Scope Scheduler admission by task owner and return the committed task ID for each SQL submission with an idempotency key. |
| [ADR-156](156-chatbook-import-result-recovery.md) | Proposed | Retain private Chatbook import results and preserve the source when interrupted destination writes have an uncertain outcome. |
| [ADR-157](157-audio-studio-section-editing-and-ready-mixes.md) | Proposed | Keep section audio state and Ready selections in Audio Studio, with browser mixdown and project export from pinned mixes or takes. |
| [ADR-158](158-editable-personal-collections.md) | Accepted | Editable mixed personal collections and separately enrolled exchange. |
| [ADR-160](160-owned-workspace-sync.md) | Accepted | Exchange an owner's named workspaces and preserve existing shared access. |
| [ADR-161](161-research-studio-files.md) | Accepted | Verify and sync saved Studio files in owned workspaces. |
| [ADR-162](162-studio-linked-presentations.md) | Accepted | Carry verified images and narration with their slides in saved Research Studio presentations. |
| [ADR-163](163-editable-studio-presentations.md) | Accepted | Edit projects in the Research workspace while preserving the independent Slides original. |
| [ADR-164](164-studio-presentation-history.md) | Accepted | Sync workspace presentation history and restore earlier versions on the same card. |
| [ADR-165](165-studio-artifact-history.md) | Accepted | Retain and restore saved Studio outputs and original files in the same workspace. |
| [ADR-166](166-studio-text-history.md) | Accepted | Include saved Studio mind maps, timelines and data tables in version history. |
| [ADR-304](304-household-invite-recovery.md) | Proposed | Reserve a server-issued AuthNZ UUID for household invite recovery and commit local acceptance in Guardian. |
| [ADR-305](305-recurring-cron-admission.md) | Proposed | Record each recurring UTC occurrence atomically with its core Scheduler task and recover interrupted dispatch from the stored cursor. |
| [ADR-306](306-ingestion-source-schedule-occurrences.md) | Proposed | Reserve recurring ingestion source slots in the catalog and bound Jobs dispatch and receipt recovery across replicas. |
| [ADR-307](307-watchlists-creation-boundaries.md) | Proposed | Scope Watchlists drafts to the current owner and retain original item provenance in private combined reports. |
| [ADR-308](308-frontend-config-service-below-api-client.md) | Proposed | Keep the frontend connection-config lifecycle in one narrow `TldwConfigService` below `TldwApiClient`, and require shared-bundle modules to reach connection config through it rather than a static import of the client (enforced as an import boundary). |
| [ADR-309](309-browser-tts-selection-ownership.md) | Accepted | Save browser TTS defaults and history atomically per authenticated account and server, separate from Playground choices and server presets. |
| [ADR-311](311-canonical-backend-search-engine-registry.md) | Proposed | Use `Utils/search_registry.py` (re-exported via `Web_Scraping/search/registry.py`) as the canonical stdlib-only owner of backend search-engine capabilities/allowlists and separate `WebSearchValidationError` from server credential errors. |
| [ADR-312](312-converge-native-notes-chat-sync-histories.md) | Accepted | Reconcile the deployed SQLite and PostgreSQL Notes and Chat histories and preserve native access controls. |
| [ADR-313](313-permanent-notes-purge-barriers.md) | Proposed | Preserve a permanent Notes identity barrier across replica restores. |
| [ADR-314](314-personal-chat-first-link.md) | Accepted | Explicit first link for retained personal Chat history. |
| [ADR-315](315-personal-chat-message-attachments.md) | Accepted | Original attachments on personal Chat messages. |
| [ADR-316](316-managed-library-originals.md) | Proposed | Native Library original exchange. |
| [ADR-317](317-native-prompt-library-exchange.md) | Accepted | Personal Prompt Library sync, recipe compatibility and native transaction ownership. |
| [ADR-318](318-reading-list-content-sync.md) | Accepted | Native Reading List content, scoped relationships and verified kept copies. |
| [ADR-324](324-dev-pr-backend-static-ratchets.md) | Proposed | Amend ADR-106 dev PR backend sanity checks to enforce blocking diff-gated `ruff`/`mypy` ratchets and the bare-Python pure-AST lint suite shared with `run_local_ci.py`. |
| [ADR-325](325-frontend-hooks-monolith-and-strict-ts-ratchets.md) | Proposed | Promote React hooks and `no-explicit-any` to ratcheted ESLint errors, enforce tight auto-shrink ceilings on `frozenUiFiles`, and require `strict: true` TypeScript on newly added frontend source files. |
| [ADR-327](327-chatbook-export-cleanup-checkpoint.md) | Proposed | Retain expired Chatbook archive paths through retryable physical cleanup. |
| [ADR-332](332-prompt-studio-four-variant-scoring.md) | Proposed | Compare two saved versions with identical training examples in one Studio job and recommend only from complete four-way evidence. |
| [ADR-333](333-visual-state-tool.md) | Accepted | Negotiate scoped, ephemeral provider expressions for opted-in native character streams. |
| [ADR-334](334-persona-shell-links.md) | Accepted | Require explicit authenticated, per-view links for Persona shell reactions to character chats. |
| [ADR-342](342-watchlist-template-ownership.md) | Proposed | Keep editable Watchlist templates and their revisions per account and publish only read-only release defaults. |
| [ADR-352](352-research-radar-monitoring-and-identity.md) | Accepted | Commit academic observations and progress atomically under one managed Watchlists occurrence. |
| [ADR-353](353-research-radar-daily-selection.md) | Accepted | Freeze one owner-scoped daily selection with versioned paper evidence. |
| [ADR-354](354-research-radar-workspace-handoff.md) | Accepted | Recover confirmed Media imports and private Workspace attachments separately. |
| [ADR-355](355-research-radar-citation-watches.md) | Accepted | Pin one-hop incoming citations to authorized evidence and reuse counted Radar windows. |
| [ADR-356](356-research-radar-ranking.md) | Accepted | Keep explicit judgments local to a Watchlist and gate optional relevance order on held-out precision. |
| [ADR-357](357-research-radar-publication-trends.md) | Accepted | Compare equal publication periods and require matching provider coverage before reporting a change. |
| [ADR-362](362-watchlists-creation-boundaries.md) | Proposed | Keep Watchlists drafts opt-in and account-scoped, and keep each report item linked to its original run. |
| [ADR-372](372-scheduler-article-text-exemption.md) | Accepted | Let audio briefings exempt article titles, summaries and links from the Scheduler's code-pattern checks; everything else stays checked. |

The proposed [ADR-298](298-data-subject-intake-replay.md) covers authorized retries of data subject requests.

The original backfill inventory is [the 2026-06-03 decision inventory](inventory/2026-06-03-decision-inventory.md). See the [2026-09-25 reconciliation](inventory/2026-09-25-decision-inventory-reconciliation.md) for current dispositions of its unresolved rows.

The proposed Watchlists decision uses indexed pending outputs to recover deferred enrichment through Scheduler. [ADR-292](292-watchlists-output-enrichment-recovery.md)

Use the [historical task-reference reconciliation](inventory/2026-09-25-adr-task-reference-reconciliation.md) when an older ADR cites a renumbered Backlog task.

[ADR-293](293-ordinary-workspace-soft-deletion.md) records the workspace soft deletion transaction boundaries.

The proposed decision on dataset snapshots for evaluation recipes is [ADR-133](133-evaluation-recipe-dataset-snapshots.md).

The proposed setup model asset publication and forced-refresh decision is [ADR-296](296-setup-model-asset-publication.md).
