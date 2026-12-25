# Workspace Source Vector Indexing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a recipient deliberately index a copied source and trust its reported search readiness without changing clone success or requiring Redis.

**Architecture:** Jobs controls admission, replay, leases and cancellation.
Media controls ordered Chroma publication and its evidence. Workspace
combines both into one projection for source status and context.

**Tech Stack:** Python 3.12+, FastAPI, WorkerSDK, SQLite, native PostgreSQL,
persistent Chroma, shared React UI, Vitest and Playwright over CDP.

**Spec:** [Reviewed design](../specs/2026-12-19-workspace-source-vector-indexing-design.md).
ADR required: yes, [proposed ADR-361](../../ADR/361-workspace-source-vector-indexing.md)
extends the existing ingest boundary under ADR-003, ADR-058 and ADR-094.
Do not change ADR-022 or activate ADR-060.

## Global Constraints

- TASK-12020.45. Stages 1-4 **Complete**; Stage 5 **In Progress**.
  Tasks 1 through 7 are authorized. Update using backlog-py and record each checkpoint,
  changed files, review disposition, skips and evidence. Keep AC 2-5 open
  until their evidence exists. Keep processing disabled until rollout gates.
- Paths below: A = `tldw_Server_API/app`, T = `tldw_Server_API/tests`,
  U = `apps/packages/ui/src`, R = `U/components/Option/ResearchWorkspace`.
  New modules/tests are named explicitly. Use existing DB_Management and
  Jobs repositories; no SQL in routes, components or worker handlers.
- Activate the repo virtual environment first. From root run each listed
  Python test file with `python -m pytest -q <paths>`, first the new case
  alone, then the whole named group. For UI run `bunx vitest run <filters>
  --maxWorkers=2` from apps/tldw-frontend. Each red run must fail for the
  intended assertion. Each green run must include regressions; fix failures
  before proceeding. Review, record results and commit by path per task.
- Database matrix: SQLite plus native PostgreSQL using fixture-owned
  `isolated_test_environment` and Jobs `jobs_pg_dsn` with
  `USE_SHARED_JOBS_POSTGRES = True` for new Jobs suites. Set
  `TLDW_TEST_POSTGRES_REQUIRED=1`, `RUN_JOBS=1` and use the supported
  test cluster. Exercise restricted roles, enable RLS and real lease
  enforcement explicitly; Jobs test defaults relax both. Skips are not passes.
- Limits from the spec: 1,024 chunks, 4 MiB total UTF-8, 32 KiB/chunk,
  1-4,096 dimensions, batches up to 32 chunks/128 KiB, native pages up to
  128, 60 s/call, 10 min total, one active Job per owner, one in-flight
  batch per executing worker, one lease-expiry redelivery at most.
  Enforce lower operator/provider limits. No implicit paid fallback.
- No real external provider in tests. No embeddings on clone, open, check
  or poll. Never log text, tokens, endpoints or raw provider errors.

## Review Focus

1. An overdue response for another owner or an old workspace must not
   restore an actionable offer or restart idle polling (Tasks 1, 6).
2. A wrong-media tail row must disappear after a crash; deletion must win
   against late publication and replay (Task 2).
3. A model swap with identical dimensions must never mix vector spaces
   or return an old cached hit (Task 3).
4. An archived failure, lost response, queue change or administrative bulk
   retry must not create a second paid successor (Tasks 4, 6).
5. Cancellation racing publication, a lost lease or an ambiguous provider
   call must never lead to both a visible result and a retryable old attempt
   (Tasks 4, 5, 7).

## Sequence

Five stages, seven reviewable commits or commit groups. Ship Task 1 alone.
Task 2 precedes 3. Task 4 can run in a separate worktree alongside 2-3
after agreeing on the proof and attempt identities. Task 5 joins 2 and 4.
Task 6 requires 1, 3 and 5. Task 7 gates enablement. Coordinate edits to
the shared Jobs manager, status contract and generated API files through
one integrator; no simultaneous edits to the same files.

## Stage 1: Truthful status

### Task 1: Separate usability and activity (findings 8, 9)

**Files:** A/core/Workspaces/{status_projection,job_status}.py,
A/api/v1/{endpoints/workspaces,schemas/workspace_schemas}.py;
U/store/workspace-source-status.ts, U/types/workspace.ts,
U/services/{workspace-server-restore,workspace-context/normalizers,tldw/domains/workspace-api}.ts,
R/{index,WorkspaceStatusBar,SourcesPane/index,StudioPane/index}.tsx and
R/workspace-server-restore.ts.

- [x] Extend T/Workspaces/test_workspace_source_status_api.py and
  test_workspace_context_api.py with the live null-job fixture: FTS and
  citation true, vectors false, no 75%, spinner or processing total.
  Cover missing Jobs, failed vectors, real ingestion and identical titles.
  Add Vitest cases in R/__tests__/ResearchWorkspace.source-status-polling.test.tsx,
  WorkspaceStatusBar.test.tsx and workspace-server-restore.test.ts.
- [x] Run those suites red. Verify current partial-to-processing mapping
  and synthetic pending reason, not an unrelated fixture failure.
- [x] Define optional `WorkspaceVectorIndex` and `WorkspaceVectorSummary`
  in the schemas and matching TS types. Use one projector for status
  and context including action, stale and retry fields. Initially expose
  no paid action. Offer revisions, route labels, predecessor identity and
  vector-specific actions belong to Task 6, not this read-only projection.
  Do not infer readiness from a media flag alone or feed
  reindex Jobs to heuristic matching. Keep ordinary ingestion independent.
- [x] Produce `isWorkspaceSourceActive(source: WorkspaceSource): boolean`
  separately from selectability. Use in hydration, footer, Studio, counts
  and the consolidated poller. Test idle, unknown, active and migration
  polling, explicit none versus implicit all, and old server responses.
- [x] Run green including StudioPane.stage3, SourcesPane.stage2 and
  workspace-status-poll-scheduler. Regenerate/check API artifacts as below.
- [x] Commit: `Report source activity independently of text readiness` (bb0143a79ea).

Independent review: resolved source identity, legacy activity and nullable
fields in cebb22ce689; resolved replacement Media fallback in 49a8caa0e51.
Scoped re-review passed. Verification and the separate selection-write
follow-up are recorded in TASK-12020.45.

## Stage 2: Durable Media and retrieval

### Task 2: Verify publication, undo and deletion (findings 3, 4)

**Files:** A/core/DB_Management/media_vector_publication.py, new
A/core/DB_Management/media_vector_proof.py, A/core/DB_Management/media_db/{api,repositories/chunks_repository}.py,
A/core/Embeddings/{ChromaDB_Library,media_embeddings,services/vector_compactor}.py,
A/api/v1/endpoints/media_embeddings.py. Include the mutation paths of
A/core/RAG/rag_service/vector_stores/chromadb_adapter.py and their tests
in T/Embeddings/test_chromadb_delete_by_filter.py: Media trash uses this
adapter too. Query changes remain in Task 3.

- [x] Extend T/Embeddings/test_media_generation_replacement.py,
  test_media_embeddings_storage_scope.py and test_vector_compactor.py.
  Fault-inject wrong metadata on a new tail ID, missing/extra/wrong text,
  nonfinite/zero vectors, same count but altered contents, stale generations,
  interrupted undo and death on either side of the journal commit.
- [x] Run red against actual persistent Chroma. Include legacy journal
  fixtures and an owner with no index; strict reads must not create it.
- [x] Add `read_vector_snapshot(db, media_id: int) -> VectorSnapshot`
  with stable media identity, monotonic source revision, ordered full
  chunk mapping and bounded content. Enforce byte/count limits at read.
  Version the journal migration under the storage session; first recover
  old pending writes using their existing format, block on uncertainty.
- [x] Implement `read_proofs(owner, media_ids) -> dict[int, VectorProof]`,
  `verify_generation(candidate, collection) -> VectorProof` and
  `reconcile_generation(attempt) -> PublicationOutcome`. Store the spec's
  proof and attempted IDs; keep abandoned generation fences distinct
  from valid older proof. Save previous values before paged mutation.
  Verify before committing. On exceptions and process restart remove all
  attempted IDs, including incorrect metadata, before restoring old rows.
  Do not certify legacy data without independent provenance.
- [x] Route explicit deletion and canonical compaction through ordered empty
  publication. Preserve existing-only cleanup, sibling vectors, legacy keys
  and cache invalidation. Check all alternate canonical writes invalidate
  stale proof. Test deletion while a provider call is suspended, repeated
  cleanup, reset, restored/edited source and interrupted settlement.
- [x] Run green with T/ChromaDB/unit/test_storage_session.py and native
  PostgreSQL snapshot/ownership tests. Inspect proof after process restart.
- [x] Commit: `Verify and fence complete Media vector generations` (c9c3c133281);
  adapter deletion follow-up in 45c3556482c.

The unversioned writer in A/core/Embeddings/media_embeddings.py already
uses the guarded manager's store_in_chroma. Keep invalidation there rather
than duplicating it at the caller. The compactor suite exercises this path
with replace_media=False, checking both affected and sibling proof.

### Task 3: Bind query embedding to search (finding 5)

**Files:** A/core/RAG/rag_service/{database_retrievers,vector_stores/chromadb_adapter,hyde,vector_search_space,evidence_accumulator}.py,
pipeline/{scope,query_prep,retrieval,run_state,self_correct,processing,augment}.py,
A/core/DB_Management/media_vector_{proof,publication}.py and corresponding
Embeddings tests; T/RAG/test_workspace_vector_{generation_search,search_space,search_pipeline}.py.
T/RAG_NEW/unit/test_rag_pipeline_types.py: preserve the existing evaluation query
embedder as a runtime-only exception, not a new public request field.
Carry verified route facts forward from publication. The existing explicit-selection
cache bypass precedes retrieval, so protect it and the request's secondary passes
instead of invalidating unrelated owners' caches.

- [x] Pause query embedding, replace with another equal-dimensional model,
  then resume. Test mixed selection, stale cache hit, deletion between
  search passes, unavailable proof and sibling exclusion. Run red.
- [x] Produce `VectorSearchSnapshot(owner, allowed_ids, generations, space)`
  from Task 2. Release the guard before embedding. Pass the snapshot into
  the Chroma adapter; compare model space and generations under the search guard
  and query before releasing that same synchronous storage session off-loop.
  Bind cache reads and writes to the snapshot. Reject mixed
  spaces; permit one bounded compatible retry only. Preserve other stores.
- [x] Run green including T/RAG/test_restricted_postgres_media_retrieval.py.
  Check FTS independence and vector-only misses without lexical fallback.
- [x] Commit: `Keep scoped vector searches within one compatible generation set` (56230d80c9d).
  Independent review approved after 3aa1c0a9df4 and 3ac2c9d171a. The expanded
  suite passed 411 tests before review; scoped fixes passed 274 in round 1,
  then 125 plus a final 34-test accumulator/pipeline run in round 2 (no skips).

## Stage 3: Execution authority

### Task 4: Reserve and recover exact attempts (findings 2, 6, 7)

**Files:** A/core/Jobs/{resource_policy,manager,admin_operations,migrations,pg_migrations,operations/resource,operations/sqlite/admission,operations/postgres/admission}.py;
A/core/Jobs/{failure_lifecycle,operations/sqlite/lifecycle,operations/postgres/lifecycle}.py;
new A/core/Jobs/operations/{workspace_vector,vector_capabilities,vector_execution,vector_recovery}.py and
A/core/workspace_vector_contract.py. Keep shared Jobs orchestration generic
and the registered payload validator independent of application startup.
Reuse Jobs/resource_contracts.py unchanged: ResourceAttempt already carries
the exact owner, resource, authority, generation, UUID, worker and lease.
Retain a minimal owner/workspace/source first-admission marker alongside
the current attempt so losing a pointer cannot turn a retry into first use.

- [x] Add T/Jobs/test_workspace_vector_admission.py with SQLite and
  jobs_pg_dsn variants. Race two processes, archive/prune, advance past
  24 hours, move queues, replay stale predecessors, and try direct create,
  aliases, bulk retry, quarantine release, bulk cancel and dry-run counts.
  Include unprivileged cross-owner and numeric-ID reuse cases.
- [x] Run red and record admission behavior. Run existing resource lifecycle
  and Claims admission tests as controls.
- [x] Register `workspace_source_reindex` as resource-required for
  `media_ingest`. Validate exact canonical settings independently of
  queue/reservation. Extend `admit_resource_job` under the existing head
  lock for atomic current-pointer and successor checks. Add indexed,
  owner-scoped `workspace_vector_attempts` and restricted worker capability
  records on both backends, including RLS, migrations and pruning rules.
  Persist winning UUID, both generations, queue and minimal terminal
  receipt; no ordinary idempotency key. Replay returns existing identity.
- [x] Implement `begin_vector_publication(attempt: ResourceAttempt) -> bool`
  as a live-lease compare-and-set mutually exclusive with cancellation.
  Protect publishing in single/bulk mutations and expiry recovery. Block
  generic terminal reactivation at the mutation boundary. Use a durable
  dispatch marker and serial reconciliation for publishing after expiry;
  never send a recovered publishing attempt through normal execution.
- [x] Add `vector_queue(base: str) -> str` for the reserved
  `workspace-vector-v1-<base>` route and compatible-worker lookup using
  DB time. Verify generic producers and normal/old workers cannot consume
  or inject this work. Test queue flags, malformed names and mismatches.
- [x] Run green with T/Jobs/test_jobs_resource_lifecycle.py and both
  test_jobs_resource_admission_sqlite.py and test_jobs_resource_admission_postgres.py.
  Verify rollback of an injected pointer-write failure on both backends.
- [x] Commit: `Bind workspace index retries and cancellation to Jobs authority`.
  Checkpoint 3cd9933f464 and review fixes f0c3c199d8b. Independent
  re-review approved. 612 Jobs/Claims controls passed before review fixes.
  The expanded SQLite/PostgreSQL run passed 179 cases, plus separate
  lock-wait and mixed-privilege expiry tests. Both 88-case renewal and
  workflow control groups passed. No rollout; see TASK-12020.45 for
  verification details and the non-blocking retention batching follow-up.

### Task 5: Authorize and execute bounded work (findings 1, 2, 7)

**Files:** tldw_Server_API/Config_Files/privilege_catalog.yaml,
A/core/AuthNZ/{permissions,settings}.py, new A/core/Workspaces/{vector_policy,vector_execution}.py,
A/services/media_ingest_jobs_worker.py and A/core/Embeddings/provider_runtime.py
only where strict route enforcement needs extension.

- [x] Add T/Workspaces/test_workspace_vector_policy.py and extend
  T/MediaIngestion_NEW/unit/test_media_ingest_jobs_worker.py. Run red
  for denied grants, override-store failure, revoked membership, changed
  route with identical label, incompatible dimensions, ambiguous dispatch,
  cancellation and proof-only recovery. Count provider calls.
- [x] Seed `workspaces.sources.index` for admin and default single-user
  only. Test catalog bootstrap and explicit grants on existing installations;
  never replace customized lists. Implement
  `resolve_vector_offer(principal, workspace_id, source_id) -> VectorOffer`
  and `validate_vector_attempt(attempt, snapshot) -> ApprovedRoute` using
  current ownership and provider policy. Bind revision to actual destination,
  credential scope, model, content and predecessor per design. Do not
  forward a user-supplied route, use silent fallback or share scoped cache.
- [x] Add the reserved consumer to the existing normal ingest lifecycle
  behind the disabled-by-default WORKSPACE_VECTOR_INDEX_ENABLED setting
  shared by the API and worker. Start after policy
  and persistent storage checks. Heartbeat every 15 s, expire at 60 s,
  withdraw on drain. Handle startup failure without breaking ingestion.
  Extend both dispatch guards; use the owner's non-admin call context.
- [x] Implement `execute_vector_attempt(attempt: ResourceAttempt) -> PublicationOutcome`.
  Preflight lower deployment/model limits, renew leases, record dispatch,
  use strict bounded batches, revalidate before each call and the cutoff,
  and invoke Task 2 with the winning Media generation. Test the status
  projection against the resulting proof: the legacy mark_media_as_processed
  helper increments Media.version, which is part of the input revision.
  Do not let projecting a successful generation invalidate its own proof.
  No provider I/O inside DB locks. Reconcile expired publishing via the
  journal and abandoned-generation fence, not by repeating embeddings.
- [x] Run green with T/PrivilegeCatalog/test_privilege_catalog_loader.py,
  T/Jobs/test_worker_sdk.py and T/Services/test_workspace_vector_consumer_lifecycle.py.
  Test each ceiling and ceiling + 1, UTF-8 bytes, slow calls, stale
  heartbeat, concurrent quota pressure and redelivery after commit.
- [x] Commit: `Run authorized bounded indexing in the media ingest worker`.

## Stage 4: Recipient workflow

### Task 6: Connect commands, status and UI (findings 1, 6, 8, 9)

**Files:** Task 1 surfaces, new A/core/Workspaces/vector_commands.py,
U/services/tldw/domains/workspace-api.ts, U/services/tldw/TldwApiClient.ts,
new R/SourcesPane/VectorIndexAction.tsx, U/components/Option/SharedWorkspaceCloneStatus.tsx,
U/assets/locale/en/{common,playground}.json and generated API artifacts.

- [x] Add T/Workspaces/test_workspace_vector_commands.py and
  R/__tests__/VectorIndexAction.test.tsx. Run red for all four request
  variants, forbidden fields, no-permission, duplicate/lost response,
  status/context parity, stale dialogs, keyboard use and free recheck.
- [x] Add a strict discriminated `VectorIndexCommand`, authenticated
  POST `/api/v1/workspaces/{workspace_id}/sources/{source_id}/vector-index`
  with expected-user, explicit permission, write, rate and quota controls.
  Implement `submit_vector_command(principal, workspace_id, source_id, command)
  -> VectorCommandResult` with exact replay before new work. Use Task 2
  for recheck, Tasks 4-5 for paid admission. Extend the common read model
  with authorized actions, offer revision, safe route labels and applicable
  predecessor UUID/generation only here. Expose the spec's 200/202
  responses and safe errors. Batch-read current attempts and proofs in
  both status routes; never scan Chroma in normal status reads.
- [x] Add the typed client method and action to owned source details only.
  Confirm the destination, model, cost and same-account effect for each
  paid action; no provider on recheck. Wire status refresh, stale-response
  suppression, focus return, localization, disabled reasons and selected
  counts. Keep the original receipt historical, without a new banner.
- [x] Run green with Task 1 suites, Vitest filters SharedWithMe,
  workspace-api.status-capabilities and ResearchWorkspaceRouteGate.
  Exercise unsupported servers, unavailable worker, tab resume, account
  change, restored legacy proof and transient storage failures.
- [x] Regenerate and check OpenAPI. Commit:
  `Expose confirmed indexing and recovery on owned workspace sources`.

Independent review approved the recipient workflow after fixes to account
binding, selection, recovery, and the separation of charge warnings from
action blockers. SQLite and PostgreSQL delivery used a mock embedding
transport; live retrieval and rollout remain gated on Task 7. See
TASK-12020.45 for the verification record.

## Stage 5: Evidence and rollout

### Task 7: Prove end-to-end retrieval and recovery (all findings)

**Files:** new apps/tldw-frontend/e2e/workflows/research-workspace.vector-index.live.spec.ts,
new Docs/Development/workspace-vector-index-acceptance.md,
.github/workflows/ci.yml where needed for new tests, and the Backlog record.

- [x] Write a repeatable live test with synthetic owner, recipient and
  outsider, two sibling sources and a distinctive copied passage. Prove
  the missing-index control fails the positive retrieval assertion.
  Use Playwright CDP with real FastAPI, WebUI, standalone ingest worker,
  clone worker, persistent Chroma and a local embedding provider. No Redis,
  browser interception, external provider, or mocked retrieval.
- [x] Clone and open; assert zero provider calls through confirmation
  cancellation. Induce a recoverable error, retry, restart, reload and
  check selected-source coverage and citations. Verify the original and
  unrelated account cannot access the copy or Job. Repeat worker checks
  embedded, absent, stale, paused, custom-queue and old-consumer isolated.
- [x] Require recipient `include_media_ids` and actual vector provenance.
  Trace the live request to confirm fallback is off; a mode label alone
  is insufficient. Pair CDP with a backend assertion on the same fixture
  using `MediaDBRetriever.retrieve_hybrid(alpha=1)`. Negative control:
  remove the target vectors in the isolated fixture, bypass caches and
  require vector miss while FTS still hits. Test exact restoration plus
  free recheck separately from confirmed loss plus explicit rebuild.
- [x] Rerun all groups and both DB modes; record versions, commit,
  branch, commands, pass/fail/skip counts and redacted evidence. Check
  desktop and narrow viewports, keyboard and accessibility. Document
  permission grants, actual queue, consumer startup, capacity, recovery
  and rollback. Disable admission, drain and reconcile before downgrade;
  do not run incompatible readers against an upgraded store.
- [x] Run gates below and independent Superpowers review. Resolve findings,
  rerun affected groups, and record residual limitations. Only then mark
  remaining criteria with evidence and commit:
  `Verify recipient-only vector retrieval and recovery without Redis`.

Evidence and limits: [recorded acceptance](../../Development/workspace-vector-index-acceptance.md#recorded-acceptance-2026-12-23).

## Repeatable gates

From repository root with the virtual environment activated, regenerate
on schema changes and check the result before each affected commit:

```sh
python Helper_Scripts/export_openapi_schema.py --fingerprint apps/packages/api-types/openapi.fingerprint.json --paths apps/packages/api-types/paths.d.ts
make openapi-drift-check
python Helper_Scripts/ci/check_shard_coverage.py --ci-file .github/workflows/ci.yml
git diff --check
```

Use `python -m ruff check`, repository mypy ratchets, pinned frontend
lint and `python -m bandit -r` on touched Python paths with the project
environment. Record new vs baseline results; no unresolved new findings.
Review the integrated diff against the actual merge base. Do not mark live
acceptance complete on skipped PostgreSQL, in-memory storage, successful
FTS alone, or a screenshot of a loading state.
