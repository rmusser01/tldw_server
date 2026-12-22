# Index a copied Research Workspace source for vector search

TASK-12020.45 | Proposed, revised 2026-12-20 | [Clone contract](2026-08-25-shared-workspace-clone-jobs-design.md) | [Implementation plan](../plans/2026-12-20-workspace-source-vector-indexing.md)

## Outcome and scope

A recipient opens an independent copy, sees what is searchable, and explicitly
chooses whether to send a source's text to an embedding provider. Neither
cloning, opening, polling, nor replaying a clone starts indexing. The
original share and historical clone outcome, warnings and omissions do not
change. Text search and citations remain available when their own readiness
checks pass, even during indexing or after failure.

The requester selected **Index for vector search** and one durable Job per
source on the existing ingest worker without Redis. Publication clears
temporary clone markers. Treat copies like other active owned workspaces:
resolve current membership without the original share or clone receipt.
Never accept a share ID. Eligibility requires visible, non-trashed owned
Media and a complete, stable ordered set of nonempty stored chunks. Do not
re-chunk, silently truncate, or index only the unvectorized remainder.
A source without usable chunks needs extraction or chunking first.
No new banner, bulk command, provider picker or automatic terminal retry.

## Approaches and ADR check

- **Selected:** explicit command on the media ingest worker. This uses existing
  Jobs deployments and the embedding runtime, at the cost of shared queue
  capacity and a worker capability check.
- The Media embeddings API uses Redis Streams for stage delivery, unavailable
  on some self-hosted installations. Running inside clone couples publication
  to provider consent and availability; API background work loses durability.
  A dedicated service duplicates ingestion and operator setup.
- ADR required: yes, [proposed ADR-351](../../ADR/351-workspace-source-vector-indexing.md).
  Follow ADR-003, ADR-058 and ADR-094. Reuse the existing storage session and
  Media generation journal (proposed ADR-095 and ADR-123). Do not replace
  ADR-022, enable dormant ADR-060 or revive the legacy embeddings worker.

## Interaction

    Source details / Harbor report
    Text ready     Citations ready     Vector search: Not indexed
    [Index for vector search]

    Index Harbor report?
    Provider: <provider>     Model: <model>     Destination: <safe label>
    This sends this source's text to <provider>. Charges may apply.
    [Cancel]  [Index for vector search]

Use the same disclosure on Retry and Rebuild. Explain that indexing the Media
item affects its other references in this account. Distinguish local from
remote processing using resolved routing, not provider name. If routing
cannot be established, do not offer submission. Never show raw endpoints,
credentials or internal errors. Cancel before submission sends nothing.
Disable double submission, restore focus, translate accessible names and
announce meaningful transitions, not each poll. Discard dialogs, in-flight
responses and cached offers on account, server or workspace switches.
After a lost response refresh before retrying; replay the identical command
rather than minting a new attempt. Shared With Me labels vector status
**at copy time** and directs users to the copy for current status.

| Current vector state | Action and presentation |
| --- | --- |
| Not configured, unsupported or no usable chunks | Explain setup, storage, worker, compatibility or preparation needed. Never imply processing. |
| Needs indexing | Index for vector search, subject to authority and capacity. |
| Queued, processing, verifying | Report actual phase and measured progress if known. Keep text usable. A stale worker shows delayed work, not invented progress. |
| Failed or cancelled | Show a safe reason, text availability if true and Retry only for a recoverable failure. |
| Ready | Show verified coverage, last verification time and Check index. |
| Proof uncertain or storage unavailable | Unknown, with a non-billable Check index when safe. No automatic regeneration. |
| Confirmed missing or corrupt after success | Show Rebuild and require fresh confirmation. |

### One projection, two independent questions

Extend both GET /api/v1/workspaces/{workspace_id}/sources/status and the
preferred /context response (sources.items and sources.summary) with the
same optional `vector_index` object per source and `vector_search` summary.
Use a common serializer, not separate defaults in the context adapter.
Include availability (not_configured, unsupported, needs_indexing, ready,
unknown, repair_required), activity (idle, queued, processing, verifying,
failed, cancelled, unknown), safe reason, verified_at, next permitted
action, opaque offer_revision, safe route labels and applicable predecessor
UUID/generation. Retain the existing sanitized job view for exact current
work. Do not persist offers in local snapshots or expose raw payloads.
Legacy clients keep their existing fields; new clients hide commands on
older servers without the extension. While WORKSPACE_VECTOR_INDEX_ENABLED
is off, omit both fields and let ordinary embeddings make a source
queryable, as releases without this feature do.

- Match owner, workspace, source, current media identity and revision.
  Unfinished work holds the owner's only slot, so show it, with Cancel,
  even after its source changed.
  Exclude reindex jobs from generic URL/title/media matching. Never attach
  another workspace's job or authorization, even for the same Media item.
  A shared verified publication can inform both owned references.
- Keep extraction, FTS, citation and tool eligibility separate from activity.
  `partially_queryable` alone is not processing. Only confirmed live work
  contributes to processing totals, poll triggers, spinners and Studio
  "still indexing" copy. Preserve real ingest and migration polling. Apply
  the command response immediately, refresh context on admission, resume
  and reconnect, and ignore pre-command responses. Missing Jobs evidence
  means unknown, not proof of failure or authority to retry.
- Show "Vector search for selected sources" and verified/selected counts
  using retrieval's implicit-all or explicit selection. Empty selection
  is not ready. Report missing/unsupported selected sources as blockers;
  unselected items retain their own state but do not block the summary.
  Only a nonempty, fully verified, compatible selection is ready. A mixed
  selection with work outstanding stays needs_indexing; disabled or
  unverifiable processing gets not_configured or unknown, respectively.
  Selection changes recompute coverage without starting work.
- Regression: the [live copy check](../../Development/shared-workspace-clone-live-acceptance-2026-09-13.md)
  showed 75% and "Processing 1 source" with no job and no configured vector
  search. Check the API, context, restore, footer, source row and Studio
  together, including no idle polling and no loss of selection.

## Command and consent contract

POST /api/v1/workspaces/{workspace_id}/sources/{source_id}/vector-index
uses a closed discriminated body. Each variant includes `action` and the
server-issued `offer_revision`. Reject extra fields including caller-provided
identity, text, media ID, model, credentials or URL.

| action | Additional required fields | Server precondition |
| --- | --- | --- |
| initial | none | Eligible current snapshot without a current attempt or verified publication. |
| retry | predecessor_uuid | Exact latest failed or cancelled attempt on this binding; cause resolved or retryable. |
| rebuild | predecessor_uuid, generation | Exact successful publication with durable confirmed loss, still current. No transient-error rebuild. |
| recheck | generation | Existing proof or recovery candidate. Strict bounded storage readback only; no provider, generation reservation or paid Job. |

Recheck is permitted with an unavailable provider when identity is still
known. Unknown storage is not permission to provision it. Recheck never
changes vectors; it may conditionally refresh or invalidate proof for the
same generation only. Return 200 for a check or exact terminal replay,
202 for active admission/replay, with the current source projection,
command outcome and exact job reference where applicable. Return 422
for malformed variants, 403 for missing permission, non-disclosing 404
for inaccessible targets, 409 for stale offer, predecessor, incompatible
space or competing work, 413 for input limits, 429 for quota/rate limits
and 503 for unavailable dependencies. Include stable reason codes, not
provider exceptions. Never report accepted when admission is uncertain.

Require the expected authenticated principal, active owned workspace write
authority, exact source membership and visible target Media. Add
`workspaces.sources.index` to the privilege catalog, seeded for admin and
the default single-user principal only. Preserve custom permission lists;
operators explicitly grant it to other roles, including existing recipients.
Apply `require_permissions` independently of `rbac_rate_limit("embeddings.create")`,
Workspace write limits and applicable quota controls. Sharing access alone
does not grant indexing. Hide actions without authority. Recheck authority
on every command and again in non-admin worker scope before provider
batches and publication. A revoked grant, changed source or inaccessible
configuration stops the attempt without new disclosure.

Offer revisions bind principal/server, workspace/source identity, stable
media identity, ordered chunk IDs, positions and text revision, effective
provider, model, dimensions, resolved destination identity, credential
owner/scope, policy and configuration revisions, and current attempt or
proof precondition. Use a server-verifiable opaque value, not a bearer
grant. Never embed credentials in it. Re-resolve from authoritative
settings; equal labels are not proof of equal routes. Resolve scoped
credentials again at execution, never fall back to a server key or another
model. Pin the approved route for the actual call. Reject redirects to an
unapproved destination. If worker credentials cannot be resolved in that
scope, disable submission. On drift return refresh-required; issue a new
offer and require confirmation. No raw text, secrets or endpoint URLs in
Jobs, metrics or logs.

## Jobs, deployment and limits

### Admission and replay

Use `JobManager.admit_resource_job` with domain `media_ingest`, type
`workspace_source_reindex` and one queue-independent `workspace-vector-index`
resource per owner. Extend the closed registration and payload validation;
do not pass a normal create-job idempotency key. Match full canonical
settings, not just a digest. Include action, binding, approved revision
and predecessor, excluding transient queue, timestamps, allocated generation
and credentials. Equal active work reuses the Job. Different active work
for that owner returns a safe busy conflict. Recheck is not a second writer.

- Use a deterministic resource request key for each authorized command.
  Separate exact replay from new admission: after current access checks,
  an identical retained command returns its existing receipt, including
  archived targets, without dispatch, provider checks or quota spend for
  new work. Never let replay authorize changed content. Return current
  readiness separately from the historical attempt. If a stale request
  cannot be proven identical, return 409 and refresh.
- The generic request receipt expires after 24 hours. In Jobs storage add
  a current-attempt pointer keyed by owner/workspace/source with media
  identity, binding revision, command fingerprint, Job UUID, queue, Jobs
  authority/generation and reserved Media generation. Index by exact UUID;
  read in bounded batches for status. Update atomically with new admission
  under the resource head lock. Check predecessor and proof preconditions
  again before dispatch. Keep the current target resolvable through archive
  or retain a minimal terminal receipt on prune. Never infer initial
  eligibility from a missing row or a list of the last 500 Jobs.
- A retry or rebuild has one successor per exact predecessor and binding;
  include generation for rebuild. Replays return that same successor, not
  a retry of it. Bind initial offers to the preceding source epoch so a
  changed source reverting to old content cannot revive old consent.
  A changed binding needs a fresh initial confirmation. After receipt
  expiry, return the identical current attempt when proven, otherwise
  reject stale commands. Retain bounded current pointers until source
  removal and terminal settlement, then expire with the replay window.
- Reserve the owner-local Media generation before new Jobs admission.
  Only the winning payload's reservation is used; unused sequence gaps
  are harmless. Jobs resource generations order attempts, not unrelated
  Media writers. Never compare the two counters. Persist the admitted
  generation on redelivery. Generic creation, type aliases, replay,
  failed-job retry, bulk requeue and quarantine release must not create
  or reactivate terminal indexing attempts on either backend. Keep normal
  cancellation, progress and live-lease recovery. Do not widen the
  VN/Embeddings retry helper or change unrelated domains.

### Worker availability

Resolve the base ingest queue from an explicit worker override, then
MEDIA_INGEST_JOBS_QUEUE, then MEDIA_INGEST_JOBS_DEFAULT_QUEUE, then default.
The override must match the producer route. Derive a reserved logical
queue `workspace-vector-v1-<base>` in the same Jobs DB. Validate length,
allowlist and round trip without truncation; reject invalid names. The
upgraded normal ingest worker runs this additional WorkerSDK consumer
in the same process when enabled, never in the heavy pool. No additional
operator service. Old queue-wide workers cannot take this new type on
their existing queue. Reserve this route exclusively for compatible
workers; prevent generic admission and reject dispatch on other queues.
Pin the actual routed queue in the admitted Job.
Look up replays across queues; never silently move accepted work when
settings change. A new successor uses the current validated queue.

Use the embedded media ingest worker or the standalone
`python -m tldw_Server_API.app.services.media_ingest_jobs_worker`.
Set WORKSPACE_VECTOR_INDEX_ENABLED on the API and worker only after the
coordinated upgrade (default off). Both require the same Jobs DB, AuthNZ
policy, owner storage, embedding
runtime and compatible schema as the API. No Redis, legacy worker, stub,
in-memory Chroma or implicit pgvector fallback. Register a short-lived
capability in Jobs storage only after startup preflight. Record instance,
queue, command version, nonsecret deployment/storage identity and database
time. Refresh every 15 seconds, expire after 60 seconds and withdraw on
drain. A failed deployment check also withdraws the consumer. Retry with
bounded backoff and register again under the then-current deployment.
Do not confuse process registration or an individual job lease
with readiness. Reject new work on paused queues, absent compatible
consumers, mixed unsupported consumers, unavailable Jobs, unresolvable
credentials or unsuitable storage; surface a setup reason. Upgrade or
drain old processes that can access this storage before enabling writes.
A positive heartbeat alone is not evidence of exclusive queue ownership.
After admission, stale presence means delayed, not failed; retain the Job,
allow cancellation and bounded refresh with backoff.

### Proposed first-release budgets

These are ceilings, not benchmark claims. Use the stricter runtime,
provider and deployment limits; validate before charging and again at
execution. Reject over-limit input as a whole; never publish a prefix.

| Resource | Ceiling and behavior |
| --- | --- |
| Snapshot | 1,024 nonempty chunks, 4 MiB total UTF-8 chunk text, 32 KiB per chunk. Read one past each limit. |
| Model | Known 1-4,096 dimensions. Reject unknown dimensions, incompatible collection dimension or incompatible active retrieval space before provider calls. |
| Provider | At most 32 chunks and 128 KiB per batch, also respect model token limits. One in-flight batch per job. 60 seconds per call, 10 minutes total execution budget including recovery attempts. |
| Storage | Read/write pages of at most 128 rows or the lower native limit. Bound staged vector values by the snapshot and dimension limits. Preflight existing snapshot/undo size before mutation. |
| Concurrency | One active indexing job per owner, one batch per executing worker, existing deployment and provider quotas still apply. One recheck at a time per owner, no provider work. |
| Recovery | No automatic retry of terminal work. At most one lease-expiry redelivery within the original execution budget. Reject unbounded provider retries; no new call after cancellation, deadline or ambiguous paid dispatch without fresh confirmation. |

## Execution and verified publication

1. Extend both worker dispatch guards. Enter the persisted non-admin owner
   scope and provider context. Validate the exact resource attempt, UUID,
   lease, cancellation, source membership, current snapshot, route, permissions
   and budgets before the first and each subsequent batch. Reject old
   aliases or unbound Jobs. Load all ordered stored chunks including
   previously indexed chunks. Preflight compatibility using existing
   metadata and model configuration, not a billable probe.
2. Use the canonical batch runtime with scoped credentials and explicit
   model, dimensions and destination. No automatic fallback in the
   media-generation convenience helper. Keep provider calls outside storage
   locks and native work off the event loop. Renew leases. Record a durable
   dispatch marker before outbound work. If the worker dies after a possible
   charge, first reconcile publication; absent a verified commit, require
   explicit retry and warn that prior calls may have been charged. Do not
   promise exactly-once billing.
3. Revalidate authority, lease, membership, content and policy immediately
   before entering publication. Fail on a newer successful generation or
   delete fence. Under the owner storage session check the current target
   and generation again. No cross-database transaction is assumed.
   Under the Jobs head and exact live attempt lock, atomically transition
   to publishing or lose to cancellation. If cancellation wins there is
   no write, and work already dispatched keeps its possible-charge warning.
   After this cutoff reject late cancellation (409; bulk skips
   and reports protected rows). Do not infer the cutoff from progress.
   Persist publishing across expiry: recovery reconciles only, never calls
   a provider or reopens dispatch. Under the Media session a recovered
   attempt must see a matching committed proof or undo pending writes and
   fence that abandoned generation before recording failure. A delayed
   writer must check this fence inside the session. If storage is
   unavailable leave settlement pending and block successors until
   reconciliation. No Jobs lock spans native or provider work. Invalidate
   caches after commit even when Jobs settlement is interrupted.
4. In the owner-local Media journal, record attempted canonical IDs (or the
   exact deterministic ID range), collection identity and candidate
   generation beside `pending`. Use separate tables: the version 1 tables
   and version number stay as the previous release wrote them, so it can
   still write, and any journal write it makes voids workspace proof. Before any write
   save every prior row for the media plus every attempted ID's prior value.
   Reject pre-existing ID collisions with another media identity. Validate
   candidate IDs and metadata before writing. Hold the storage session
   across all pages, obsolete-tail removal, verification and commit.
5. Read back actual documents, metadata and vectors by exact IDs and by
   target-media filter, in bounded pages. Require the exact positive ID
   set, correct owner collection and media, matching canonical text,
   chunk mapping, model/provider, dimensions and finite nonzero vectors.
   No same-generation/count shortcut. Before committing, a failed check
   or interrupted write removes every attempted ID even if its metadata
   is wrong, then restores prior rows. Use the same idempotent recovery
   after process death. Missing rollback authority or failed recovery
   blocks reads until repaired; never clear pending on uncertainty.
6. In the transaction advancing `published` and retiring undo data, write
   `media_vector_proof` keyed by media ID: stable media identity, generation,
   collection identity, ordered input revision, embedding-space fingerprint,
   chunk count, publishing Job UUID and resource authority where applicable,
   verification time and validity. Also retain the bounded committed outcome
   needed to settle an interrupted attempt. Job history is not proof.
   Check the durable commit before undoing an ambiguous transaction or
   repeating any work. Project Media flags conditionally on the current
   generation only. Never convert a committed publication into a failed copy.

### Invalidation, recovery and search

- All writers sharing the index must participate. Another replacement
  either supplies equivalent proof or invalidates the old proof atomically.
  Route explicit embedding deletion through a newer, verified empty
  replacement with a tombstone, even when no vectors remain. Prevent
  delayed jobs from resurrecting it. Include the vector compactor's
  canonical collection cleanup; preserve existing-only lookup and legacy
  cleanup. Do not provision a collection to delete absent data or advance
  the same tombstone on every sweep. An intentional deletion is not
  corruption; require a fresh initial offer bound to the tombstone.
  Content edits, removal, collection reset, model/route drift and restore
  invalidate old readiness by revision, identity or epoch mismatch.
  Vectors hold chunk text only, so a title edit invalidates nothing. After
  a content edit the stored chunks still hold the old text: stop searching
  its vectors at once, and offer a fresh initial index only when the source
  has been reprocessed into current chunks.
  Restore Jobs, owner data and journal together while quiescent; disable
  writes on unverifiable rewind. No out-of-band mutation is assumed safe.
- Normal status reads join current revision and configuration to proof,
  publication head and attempt, without scanning Chroma. Missing legacy
  proof is unverified, not success or automatic paid work. Certify on
  strict recheck only with independent evidence for the same generation,
  content, route and preprocessing revisions. Model/provider labels and
  dimensions alone are insufficient. Without that evidence or a published
  generation, require an explicitly confirmed initial index. A transient
  error preserves prior evidence but reports unknown. Confirmed damage
  invalidates the current proof and enables rebuild only with the named
  successful predecessor. For legacy/foreign publications without a
  workspace predecessor, require a new initial offer bound to the observed
  invalidation. Never modify the old clone or Job outcome.
- A selected set must have one compatible retrieval space (including
  model, provider, dimensions and relevant routing/preprocessing revision).
  Reject mixed spaces for vector search, even at equal dimension. Explain
  which sources to deselect or align. Do not let unrelated unselected
  sources change selection coverage. A nonempty collection with conflicting
  dimensions is a setup blocker, never permission to delete that collection.
- Resolve the exact allowed media set and snapshot its published generations,
  validity and space under the search guard. Release before query embedding.
  At the actual vector read, compare that snapshot under the same storage
  session as search. If changed, discard results and retry once only if
  the same approved route and query embedding remain valid; otherwise
  return unavailable. Revalidate each search pass and scope caches by
  owner, selected media, space and generations. Never hold a native lock
  across an await. Text search remains independent; label fallback honestly.

## Acceptance and release

1. SQLite and native PostgreSQL (restricted roles): prove grants, isolation,
   revocation, queue routing, duplicate admission, archiving, receipt expiry,
   competing successors, generic retry exclusion and bounded worker recovery.
2. Real persistent Chroma: inject failure and process death before and
   after commit, wrong metadata, deletion, restore, zero vectors, dimension
   changes and concurrent same-dimension model swaps. Verify rollback,
   owner/sibling isolation, cache invalidation and no extra provider call.
3. Vitest and API contracts: both status surfaces, old servers, selection,
   stale responses, keyboard use, idle polling and mixed readiness. Check
   generated OpenAPI, docs, lint, Bandit and independent review.
4. Live FastAPI, standalone worker without Redis, persistent Chroma, local
   embeddings and WebUI over Playwright CDP. Clone, open, cancel confirmation,
   submit, induce failure, explicitly retry, reload and verify citations.
   Assert zero provider submissions until confirmed. Require a scoped
   vector-only hit using recipient media IDs, no sibling or original, and
   no lexical fallback. Hide the target vectors in an isolated fixture:
   the same vector query must miss while FTS still hits. Test independent
   branches: restore the exact generation and recheck for free (no rebuild
   offered), or confirm loss, explicitly rebuild and verify a new generation.
   Record evidence without secrets or source text.
