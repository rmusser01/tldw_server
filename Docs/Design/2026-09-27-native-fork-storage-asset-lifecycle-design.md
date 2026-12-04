# H2 native fork storage and asset lifecycle

Date: 2026-09-27
Task: TASK-13261.12
Status: Written spec approved on 2026-09-27; requested additional review resolved.
Atomic ownership execution is authorized; baseline validation and the first task are in progress.
Source baseline: server dev f4bcc9bd70b12e2aae71d1633bff0053946d0314.
Design source seams were checked on this baseline. Implementation was rebased onto dev
`f4b69eabea7a1c72013cbb66275ce4d187e2dd69`; its intervening changes affect the license-gate CI only.
This baseline includes merged server PRs #2968 and #3002. Chatbook PR #2822 is also merged.

## ADR check and scope

ADR required: yes.
Governing decisions: [ADR-049](../ADR/049-chat-history-selection-ownership.md) and
[ADR-050](../ADR/050-native-chat-fork-storage-lifecycle.md).
Accepted decision: [ADR-121](../ADR/121-native-chat-asset-byte-and-quota-lifecycle.md).
Verified byte ownership, reservation reconciliation and erasure completion add durable
cross-store lifecycle rules. The accepted rationale of ADR-050 stays unchanged.

The requester approved completing the internal H2 storage and asset lifecycle in
three increments, and approved the ownership/cleanup boundaries on 2026-09-27.
Ordinary permanent deletion removes the chat immediately and records durable cleanup;
explicit chat erasure remains incomplete until removal is verified.

This specification completes the storage boundary needed by later native fork
services. It does not expose the public fork or retention API, enable a client
capability, implement frozen next-send composition, enroll Sync owners, or close
overall parity. It builds on the [H2 design](2026-09-18-chatbook-h2-native-fork-design.md)
and narrows the unfinished storage, byte, quota and destructive lifecycle work.
No Chatbook dependency or conversation/synchronization responsibility belongs to
tldw-agent.

## 1. Current owners and confirmed gaps

| Owner at the baseline | Existing behavior | Remaining work |
| --- | --- | --- |
| DB_Management/chacha/native_fork_store.py | Immutable owner/key/request receipt, attempt generation, lease, workspace admission, gone resolution | Atomic final child commit and final-source revalidation |
| DB_Management/chacha/native_chat_asset_store.py | Candidate reservation/prepared descriptor and database reclamation fence | Claim adoption/release, reference invariants and physical proof |
| DB_Management/chacha/native_fork_schema.py | Operation, candidate, claim, reference and quota-intent tables | Migration for new constraints and owner erasure barrier |
| DB_Management/chacha/conversation_store.py | Soft/hard delete burns creation receipts; protected restore | Atomic hard-purge claim release and retryable cleanup |
| DB_Management/ChaChaNotes_DB.py | Workspace closure before enumeration and residual checks | Reuse release machinery in all destructive cascades |
| services/storage_quota_service.py and AuthNZ repositories | User/team/org quota authority, cached usage, recalculation | Idempotent native reservations, fresh native totals and reconciliation |
| core/Sync/v2/blob_store.py | Verified chunks/hash publication and secure namespace deletion | Native writer/cleaner guard and verified staging removal |
| services/admin_data_subject_requests_service.py | Selected-category erasure; chat handler uses direct per-user SQLite SQL | Configured backend, write barrier and verified cleanup before completion |
| Jobs WorkerSDK and Services lifespan | Durable execution and lifecycle management | Cleanup handler and bounded discovery of unqueued durable work |

All SQL remains in DB_Management abstractions or the existing AuthNZ repository
boundary. Services compose them; endpoints never implement a second lifecycle.

## 2. Atomic ownership and immutable receipts

A new final-commit method on NativeForkStore consumes the authenticated
AuthorizedNativeOwner, immutable operation/request identity, live attempt generation,
coherent source selection/context fences, validated projected context and exact
prepared candidate IDs. These are internal service inputs, not authority supplied by
request fields.

Before any graph insert, resolve the existing operation. A committed receipt returns
its stored child/map without recapturing the source. Gone, expired and rejected keys
cannot become fresh reservations. A conflicting request remains a conflict.

For a preparing operation, one caller-owned ChaCha transaction:

1. Locks operation, owner lifecycle barrier, destination workspace when applicable,
   conversations in stable ID order, then candidates/claims/references in stable key
   order. Destructive work uses the same ordering.
2. Requires current authorized owner/scope, an open destination, a live generation and
   unexpired server-side lease. Revalidates source history, settings, accepted
   behavior/context, attachment manifest and selected asset revisions using the
   original fences. Changed or deleted source fails before any child persists.
3. Reads the source with existing strict ordered-image behavior and invokes the
   existing pure projector. Unsupported effects or representations fail before
   publication; live character/provider/tool readers cannot replace accepted values.
4. Requires each adopted candidate to be prepared, owned by this operation/generation,
   physically verified by the native adapter, and backed by its confirmed quota
   reservation intent. Rejects reclaiming/discarded candidates and descriptor mismatch.
5. Inserts the child, selected message map, ordered embedded image bytes, child-local
   settings/binding/snapshot metadata, live claims and references; marks candidates
   adopted and stores the immutable committed receipt/result in that transaction.

There is no network, byte transfer, provider call, Jobs enqueue or AuthNZ work in
this transaction. Publication keeps the already verified immutable namespace key;
readiness never depends on a postcommit rename.

Enforce uniqueness of a claim revision within its conversation and exact
conversation/owner agreement between each reference and claim. A physical candidate
may belong to only one conversation; multiple references within that conversation
may share its claim. Initial children have independent physical namespaces even
when content hashes match. Neither copied source IDs nor hash equality grant ownership.

Storage backing is typed and mutually exclusive for each owned reference:

| Storage kind | Backing and ownership | Physical/quota work |
| --- | --- | --- |
| file_candidate | Exact live candidate-backed claim in the same conversation | Verified native file, one native reservation and durable cleanup |
| embedded_message_image | Exact child message_images row identified by child message ID/position, with verified bytes/hash/MIME/order | Existing DB image accounting; no filesystem candidate or native charge |
| unavailable | Child-local safe descriptor/reason and reviewed role/context flag; null byte hash/backing | No claim, fake file, synthetic empty hash or byte charge |

Extend the reference model with a validated storage-kind discriminator and exclusive
backing constraints. Only file references require a candidate-backed claim; embedded
references require a matching owned child image row; unavailable references require
no byte backing. Return the complete typed manifest without silently dropping markers.
This refines H2's general asset-claim description into concrete persistence branches;
public marker resolution and asset consumers remain separate work.

Allocate child-local integer claim/reference revisions explicitly. Reviewed source
revisions are opaque strings, including digests: preserve them in accepted provenance
and remapping, never cast them to integers or use them as child-local counters.
The same atomic transaction copies ordered images, constructs all reference branches
and persists source-to-child asset/reference mappings. Wrong backing, owner, duplicate
position or mismatched hash fails with no partial child. Later generic image edit or
message-delete paths cannot leave stale owned references: a native-aware transaction
updates reference/backing and manifest fences together, or the mutation is rejected
until that path is qualified. Hard chat purge/erasure removes the owned inline graph
without manufacturing filesystem cleanup obligations.

The ordinary storage APIs still cannot strip protected native identity/projection,
reparent a claim, or import/upsert native state through a lossy legacy serializer.
Native Sync admission remains disabled under the existing H2 rule.

## 3. Verified bytes and physical writer fencing

A narrow internal native asset adapter reuses LocalSyncBlobStore byte mechanics at
DatabasePaths.resolve_user_base_directory(user_id)/chat_assets. It does not join
the Sync coordinator, enrollment or garbage collector.

The initial supported topology is one authoritative host and qualified local
filesystem per physical root, with multiple processes using the same OS guard.
PostgreSQL may be remote; it does not make different local roots equivalent.
Distributed/shared filesystems are unsupported until their lock and identity semantics
have separate evidence. This does not introduce a storage broker or agent dependency.

Persist an opaque storage authority ID/root generation on candidates and quota
bindings, allocated from trusted server configuration and a securely created durable
root marker. Before any preparation, prepared publication or cleanup, verify the
expected authority, root marker and supported filesystem. Only a worker bound to
that authority may perform I/O or certify absence. Jobs routing includes authority
identity and handlers still check it; queue affinity alone is insufficient.

A missing marker, unavailable mount, changed root or wrong host is a durable blocker,
never proof of absent files. Do not call the blob store's automatic root initializer
to repair that absence while candidates exist. Root bootstrap occurs separately before
first admission, with no outstanding authority binding; root relocation/restoration
requires explicit reconciliation, not an automatic generation change. Unresolved
pre-upgrade candidate authority remains blocked until verified owner-bound repair.

Namespace/upload IDs are server allocated and uniquely reserved across clients sharing
the owning physical root. A candidate guard cannot protect a namespace assigned to
a different candidate. Enforce uniqueness/binding in storage and reject collisions;
never infer exclusive ownership from a caller-supplied ID or hash.

Reserve an opaque candidate namespace/upload ID and ChaCha quota intent first.
Confirm the same quota key through StorageQuotaService before the first byte write.
Bind an immutable transfer layout to expected bytes and effective destination limits:
fixed chunk size, exact index/offset range and exact final chunk length. Bound source
reads, validate each chunk and distinct cumulative staged size before writing, and
reject extra/out-of-range/duplicate-layout chunks. Same-index/same-bytes retries are
idempotent. Assembly checks the declared ordered layout and aborts before writing past
expected size or the effective ceiling. Zero bytes use an empty layout. These bounds
must live in the native adapter: the raw blob helpers do not inherit SyncService's
admission checks. Staging/assembly scratch remains bounded; quota still accounts for
logical retained bytes rather than guaranteeing peak filesystem capacity.
Unknown reservation response is reconciled by that key; it is never permission to
write or reserve a new key.

Every chunk writer and final publisher acquires one stable candidate I/O guard
outside deletable upload/blob directories. While holding the guard it performs a
short DB read to verify generation, live lease, candidate state and owner admission,
closes the DB read transaction, then writes bytes. It holds no DB lock while waiting
for the guard and performs no byte I/O within a DB transaction.

Cleanup first commits the non-adoptable reclaiming fence, closes its DB transaction,
then obtains that same guard. An already admitted writer may finish while cleanup
waits; cleanup removes its output. A waiting stale writer must recheck the fence
and cannot recreate a path after cleanup. Process death releases the OS guard.
The existing GC-only lock is insufficient because publishers do not acquire it.
Byte mutation is permitted only while the candidate is reserved. Retain the guard
through final verification and the short reserved-to-prepared DB transition, then
release it. Prepared/adopted candidates are immutable; waiting publishers recheck and
cannot write them. Persistent guard files are not unlinked during ordinary release
or candidate cleanup, avoiding different-inode locks for the same guard path.

Verify full SHA-256, actual size, supported MIME/representation and destination
limits before prepared publication. Translate the stored lowercase 64-digit hash
to the blob store's sha256-prefixed format explicitly. Zero-byte supported
representations remain valid: verify the empty-byte digest and size and provide guarded zero-byte removal in the native adapter. The current Sync
delete helper requires positive size and cannot be called unchanged for these files.
Original bytes and extracted UTF-8 text are different representations. A generated
revision is retained exactly; no regeneration, remote fallback, hidden export consumption or shared source path
is permitted. Reuse advertised ingestion/native limits and recheck changed effective
limits at final commit.

Cleanup removes and verifies the exact final blob, staging chunks and publisher
temporary files for that candidate. The current discard_upload helper can suppress
errors; return alone is not removal proof. Namespace/root containment, secure
no-follow directory access and exact identity checks remain mandatory. Unsupported
secure-lock/deletion platforms return unavailable capability, with no unsafe fallback.
Storage corruption/path substitution remains an actionable retry/blocker; do not
unlink unrelated content to make a cleanup count reach zero.

Expired attempts do not automatically acquire another generation. Reconcile and
drain all earlier candidates first. The existing five-minute lease remains the
baseline; lease renewal is not a hidden requirement or permission to revive an
expired attempt. A slower preparation produces a recoverable fenced outcome.

## 4. Quota authority and accounting

Extend StorageQuotaService with candidate-keyed reserve, resolve and release.
The authoritative key includes authenticated user, client namespace, operation
kind/ID, candidate ID and attempt generation. The immutable reservation also binds
expected bytes, storage namespace/authority and applicable user/team/org pool identities.

Determine those budget IDs through current trusted membership/authorization,
not request fields. Replay validates the stored key/descriptor and returns the same
reservation; changing membership does not move or release an existing charge.
Release uses the originally charged pools even if the user later leaves them.
Allocation and released-key authority must not cascade with removable quota
configuration or team/org rows. Keep immutable non-reused pool identity and retired
pool bindings for settlement and preserve released-key tombstones permanently; release against the original retired pool remains
possible. Recreated quota configuration for the same surviving pool includes its
active N; a newly created entity cannot inherit another pool's identity or charges.

AuthNZ stores the authoritative reservation ledger in its own transaction.
Serialize the authoritative reservation key first, then lock the durable user pool
authority row, team pool authority rows in stable ID order, and organization pool
authority rows in stable ID order. These lock targets survive quota-configuration
removal and pool retirement; a missing configuration is not missing ledger authority.
Reserve and release use this same order; the current combined checks do not supply
a shared transaction lock protocol. Read current legacy usage and active native
charges without the TTL admission cache, then insert the unique allocation.
Unlimited pools still carry a reservation record.
Native quota/service failures fail closed before byte writes.

Let L be existing legacy accounting excluding the managed chat_assets tree, and
N the fresh sum of active native reservations. Reserved, prepared, adopted and
reclaiming bytes remain in N until confirmed removal and release. Adoption does
not allocate a second charge. Native file bytes never also call update_usage.

Existing quota checks, combined checks and public storage summaries use L + fresh N
exactly once, including when L comes from a cache. Recalculation excludes the exact
resolved managed root where it overlaps scanned roots, persists only L, then reports
L + N. It never stores that aggregate back into L. Apply the same split to team/org
summaries and recalculation. Current embedded-image DB and other legacy accounting
semantics remain explicit; this is not a new per-image or global physical-space cap.

ChaCha persists reserve/release intents before each external quota operation.
Reservation acknowledgment is required before writes/adoption. Release intent is
issued only after guarded, verified removal; a lost reply resolves the original key.
A conservative outstanding charge is retained while an outcome is unknown.
Reserve and release serialize on the same authoritative unique key. Releasing a
not-yet-recorded allocation creates an uncharged permanent released-key tombstone,
bound to the trusted candidate identity; a delayed reserve cannot allocate after it.
If reserve committed first, release uses its stored pool bindings. This closes the
release-before-late-reserve race without guessing that an absent lookup is final.
Only lifecycle cleanup with verified removal may issue this terminal release; no
public quota endpoint grants it. No database transaction spans ChaCha and AuthNZ.

This prevents two native reservations from spending the same native-visible allowance.
It does not repair inherited legacy check-then-write races, legacy counter accuracy,
or temporary peak disk usage. A previously admitted legacy write can still race a
native reservation. Tests and rollout reporting must retain that limit.

## 5. Deletion, restore and explicit erasure

| Action | Logical state | Claim/byte/quota behavior |
| --- | --- | --- |
| Soft-delete/trash | Creation receipt is permanently gone | Claims, bytes and charge retained for restore |
| Restore | Existing chat restored only in an authorized open scope | Same exact claims/bytes; never revives creation receipt |
| Ordinary hard purge | Chat removed immediately after DB commit | References removed, claims released and cleanup eligibility persisted atomically |
| Workspace hard delete | Existing durable workspace closure/cascade | Every child uses the same purge machinery; cleanup outlives workspace row |
| Bulk/admin/import replacement | Existing authorized scope and operation semantics | Same owner-bound per-chat purge machinery; no raw native-row bypass |
| Explicit chat erasure | Owner-wide chat write barrier, then verified cleanup | DSR cannot report completed while native bytes, staging or accounting remain unsettled |

Hard purge burns all receipts targeting the child, releases only that conversation's
claims, removes its references and deletes the graph in one transaction. Released
claims/candidates/intents survive the chat row; they are the cleanup outbox. Cleanup
rechecks that no live claim remains. It must reclaim an adopted candidate after its
last claim is released even if its operation receipt remains committed or gone.

To preserve operation-before-conversation ordering, pre-read the destructive operation
set, lock keys in sorted order, then lock/revalidate conversations and claim bindings.
If that set gained a required operation, release and retry before any mutation;
never acquire a newly discovered operation lock while holding a conversation lock.
Bounded contention returns a retryable conflict with no partial graph deletion.
Workspace begin-close retains its existing short, separately committed barrier.

The explicit chat-erasure handler must use the configured CharactersRAGDB backend
and trusted subject owner, covering global and workspace chats and unadopted candidates.
A new per-client ChaCha lifecycle row stores open/erasing state and the active erasure
epoch. Separate durable erasure receipts bind each accepted DSR request ID to that
epoch and retain its verified completion, including after later erasure epochs.
Native reserve/prepare/adopt and all chat create/append/edit/restore/import/Sync
writers enforce the same barrier. Before asynchronous preparation or deferred work,
each accepted write captures a trusted owner admission epoch. Closure advances that
epoch; reopening never makes an earlier write token current. At every DB mutation,
lock the lifecycle row before workspace/conversation/message/metadata locks and
require open state plus equality with the captured epoch. Existing row-first message
writers must be adapted to that order. Old queued create/import/generation work
returns a fenced conflict after erasure instead of reintroducing erased content.
Begin-erasure locks only that lifecycle row and commits closure before enumeration;
it does not hold an owner lock while subsequently acquiring operation locks.
Cleanup remains authorized while ordinary admission is closed.

Concurrent chat-erasure requests may join the active closed epoch under the barrier
lock, with each request binding persisted. Retrying an already bound request resolves
its original epoch, even after a different request starts a later epoch. A new request
after reopening creates a new epoch. A stale worker cannot reopen a newer epoch.
Drain preparing operations and candidates, purge selected chats through the store,
verify all owned native final/staging bytes removed, and settle quota releases.
Remove or irreversibly redact owner-bound conversation/message sync_log payloads
for every historical version, including entries whose graph rows were previously
hard-deleted. Graph deletion does not cascade into these content copies. Use trusted
client/entity ownership, preserve only content-free deletion markers where needed,
and verify no owned chat text, titles or lineage payloads remain queryable.
Also include subject-owned chat-macro execution context_snapshot, normalized chat
arguments, run/branch content and final outputs in the inventory, even when the chat
row was already removed. These server records are independent content copies, not
user exports. Preserve only content-free operational status and burn execution identity;
a late macro worker must not recreate erased output. Capture/persist the original
admission epoch at run acceptance and recheck it at every output/branch write,
including resumed jobs. Unrelated authored macro registry templates are preserved.
Reconcile chat search/index projections as part of graph purge. This cleans existing local
records without enrolling native owners in Sync. Then redact canonical request/result
payloads, snapshots, source/child mappings and nonessential asset metadata.
In one cleanup transaction, transfer accepted operation keys to a minimal directly
owned erased-key table keyed by client/kind/operation ID,
then remove their settled candidate/claim/intent and content-bearing operation rows.
The minimal table has no child/workspace/content digest or cascading chat FK. Reserve
and resolve check these burned keys, including after owner-barrier waits and before
any fresh admission; they return gone without inspecting an erased request or source.
The transfer preserves ADR-050 key non-reuse and app-role tenant isolation. Erasure
cannot delete this key authority as an incidental graph cascade.

Do not drop the per-user DB or account cleanup authority while work is outstanding.
Account removal that also deletes this authority requires preserved minimal burned-key
authority or irreversible namespace revocation first; otherwise refuse that final
step. This increment adapts the chat category and its native assets, not unrelated
DSR categories or an assumed full-account deletion implementation. Completion covers
managed server records and native byte namespaces; it does not certify removal from
independent client replicas, user-created exports/backups or forensic database pages.
Those require a separate retention/erasure contract. A later fresh user import is a
new admission; pre-erasure accepted work cannot become one silently.

The DSR stays executing while retryable cleanup runs, or failed with durable retry
information for a terminal blocker. It never reports completed because SQL row counts,
a missing job, or a timeout suggest success. Persist verified epoch completion before
opening admission; reopening CAS checks the same epoch/request. A crash before DSR
status acknowledgment resumes the completed epoch rather than erasing newly admitted
chat data again. Cancellation does not reopen a partially erased owner.

## 6. Recovery execution and completion proof

Use Jobs/WorkerSDK for cleanup execution and admin-visible retries, under an owned
chat-assets domain, consistent with ADR-003 and Services lifecycle ADR-021.
Job payloads carry opaque cleanup identity, not prompts, paths or credentials.
Handlers re-read trusted durable descriptors and current lifecycle state.

Erasure itself has durable orchestration, beyond per-candidate cleanup. Persist
a versioned new-protocol execution receipt with trusted subject/category authority
and per-request identity in AuthNZ before publishing executing status or starting
erasure; persist the ChaCha epoch phase and its delivery generation in the
same transaction as owner closure. Discover both executing accepted-but-unbound
requests and every unfinished epoch, including owners with no native candidates.
Only a verified new-protocol unbound receipt can start or bind an epoch. Preexisting
legacy executing requests, unfrozen subjects or unknown destructive outcomes are
visible manual-recovery blockers; never infer they are unstarted or resolve an old
mutable identifier to a different account automatically.

Epoch phases cover drain/purge, local-content redaction, physical/quota settlement,
verified completion, reopening and pending DSR acknowledgment. Phase Jobs re-read
trusted state and resume the recorded phase under CAS. A crash after closure and
before enqueue/purge must remain discoverable. A completed epoch awaiting AuthNZ
status acknowledgment is also discoverable; it does not re-erase newly admitted data.
The authorized execute endpoint returns/resumes the existing request's durable state
instead of rejecting an executing request unconditionally.

Persist the chat-category outcome per request. For a mixed-category DSR, retain
acknowledged category results and resume only incomplete work; do not blindly rerun
the existing whole category loop. An uncertain non-chat category outcome becomes an
explicit blocker rather than permission to repeat erasure on new data. This adds
bounded recovery bookkeeping to the current orchestrator, not new erasure handlers
for unrelated categories. Request completion requires every selected category's
acknowledged outcome; a chat cleanup job alone cannot mark the whole DSR completed.

ChaCha candidates/released claims/intents are the authority; Jobs are delivery.
A bounded startup/periodic reconciliation pass discovers durable unfinished records
and idempotently enqueues missing jobs for the stored delivery generation. It honors
durable next-attempt time, Jobs pause/drain and terminal blocker state; it cannot
defeat backoff by issuing a new job on every scan. A failed enqueue cannot lose cleanup.

Jobs admission replays terminal idempotency rows and the existing retry-now control
does not requeue an exhausted job. Therefore retain a separate durable delivery
generation, distinct from the candidate attempt/identity. An authorized cleanup retry
CAS, bound to a stable retry-request ID and expected delivery generation, advances
that delivery generation and clears its blocker/next-attempt state;
discovery then uses the new idempotency key to create one runnable job. Repeated
requests for the same retry transition do not advance again. Existing eligible Jobs
retries remain usable within a delivery generation. Exhausted/cancelled deliveries
remain blocked until this authorized transition; a terminal success with unfinished
canonical state is an explicit consistency blocker. The cleanup admin control must
compose this transition with existing Jobs controls rather than claim existing
retry-now alone can resume exhausted work. New deliveries still honor pause/drain,
retain failure history and never change candidate identity or cleanup authority.
Workers use generation/candidate CAS plus the OS I/O guard; at-least-once delivery
cannot delete live bytes, double-release quota or change another owner's outcome.
A paused/unavailable worker leaves pending work visible and erasure incomplete.
No in-memory task, browser or requester login is required to finish cleanup.

Track candidate cleanup state, attempts and bounded failure codes, last/next attempt
time, and release confirmation without recording secrets. Operational status distinguishes
logical deletion from pending physical cleanup. An ordinary delete's existing 204
means the graph is removed, not proof that every file is already removed.

Completion is proven on the bound physical authority by verified namespace/staging
absence, no live file claims, matching released quota authority and the same candidate generation. Only then finalize
discarded state. Missing or mismatched evidence retains the record/charge and retries
or reports a blocker. Recovery covers reserve-before-ack, publish-before-prepared,
adopt-before-response, purge-before-enqueue, unlink-before-release and
release-before-ChaCha-ack crashes. Time alone never proves an outcome.

## 7. Delivery and acceptance

Deliver three reviewable increments; each has its own linked Backlog task, TDD,
focused qualification, independent P1/P2 review and commit.

1. Atomic ownership: final commit, claim/reference constraints, release and durable
   owner barrier. Real transaction tests produce an internally usable child graph;
   synthetic prepared descriptors do not claim physical qualification.
2. Verified bytes and quota: guarded native adapter, exact cleanup, authoritative
   reservation ledger and all affected existing accounting readers.
3. Destructive integration and recovery: single/bulk/workspace/admin/import paths,
   configured-backend chat erasure, Jobs discovery/worker/lifespan and completion proof.

| Gate | Required evidence |
| --- | --- |
| L1 Atomic graph | SQLite/PostgreSQL rollback at every child/message/image/settings/snapshot/claim/ref/receipt write; same-key concurrency yields one child/map |
| L2 Source/owner fences | Wrong owner/scope, changed history/settings/manifest, expired generation, workspace/owner closure and protected import/Sync rejection |
| L3 Physical races | Real byte root; held chunk writer and final publisher versus cleanup; process death, staging/temp cleanup, symlink/path swap, wrong-host/missing-root refusal, growing source/extra chunks/assembly ceiling, prepared freeze and unsupported secure platform |
| L4 Fidelity | Exact document original/text and generated revision hash/size/MIME; embedded ordered images; zero-byte verified preparation/removal; embedded and unavailable backing branches; opaque source revision remapping; source/child deletion independence |
| L5 Quota | Concurrent native admissions; primed legacy caches; reserve/release lost replies and release-before-delayed-reserve; L+N unchanged by recalculation; original shared pools after membership change, quota-config recreation and pool retirement |
| L6 Destruction | Trash/restore with cleanup running; hard purge, bulk, workspace and admin; adopted/gone candidate reclaimed after last released claim; new operation-binding interleaving |
| L7 Erasure | Configured SQLite/PostgreSQL, both scopes, unadopted bytes, simultaneous writers blocked and pre-erasure queued work fenced after reopen; sync_log and macro-run residual content absent including already hard-deleted chats; late macro output fenced; unlink/quota failure prevents completed; old-request retry after a later epoch; epoch completion/status/reopen crash |
| L8 Delivery recovery | Closure-before-purge crash with no candidates; accepted-but-unbound DSR; mixed-category acknowledgment/unknown outcome; completed epoch before DSR ack; crash before enqueue, duplicate job, restart discovery, paused worker, exhausted/cancelled job followed by one authorized new delivery, duplicate retry transition, lost release acknowledgment and erasure retry after completion |
| L9 Regression/rollout | Existing H1/native migration/Persona/workspace/Sync guards, applicable auth modes, legacy-row upgrade blockers, coordinated writer cutover/rollback guards, scoped lint/compile/Bandit and truthful disabled public capability |

Use real repository SQLite/PostgreSQL fixtures and app-role RLS checks. Unavailable
PostgreSQL or platform support is reported as unverified, never a passing gate.
Use deterministic event/barrier interleavings rather than sleep-based timing tests.
Property-based state-machine tests cover: no duplicate child per key, no reclamation
of a live claim, no write after a drained fence, and no quota release for unknown bytes.

Before enabling the new erasure/lifecycle handler, drain and upgrade all API,
import, Sync, macro and other background chat writers to the admission-epoch protocol.
Existing queued work without a trustworthy original epoch is fenced or explicitly
reconciled; it never receives the current epoch merely by restarting. A rolling
mixed-version writer deployment cannot qualify these guarantees. Keep the handler
disabled until the coordinated cutover and real deferred-writer tests pass.
Once native claims/cleanup or erasure epochs exist, rollback to code that ignores
these records/barriers is unsupported; preserve recovery capability and forward-fix.
Public native-fork capability flags alone do not protect ordinary chat writers.

New upgrades use additive lifecycle columns/tables and separate new migration/RLS
catalog inputs; preserve historical five-table native-schema recognition. Preflight
existing namespace/reference/backing/revision collisions without deleting/deduplicating
receipts. Unresolved rows remain non-adoptable with owner-visible repair blockers;
keep legacy ordinary reads and qualified recovery available. Tightened active-row
constraints apply to validated bindings; do not make a whole owner DB inaccessible
before its preserved records can be reconciled through DB_Management repair seams.

Recheck current migration versions, ADR numbering and dev source before implementation.
Do not rewrite deployed H1/H2 migrations; add transactional upgrades preserving their
existing receipts and candidates. Run new regression tests red, then green and focused
affected checks. Keep public native-fork capabilities disabled until the later end-to-end
fork, context consumers and both full-page clients have their own acceptance evidence.

Written-spec approval precedes the new implementation plan. Existing broader H2
plan/task status is not changed to complete by this design.

Earlier independent review: [two-pass findings and resolution](../Reviews/CHATBOOK_H2_NATIVE_LIFECYCLE_DESIGN_REVIEW_2026_09_27.md).
Additional review: [findings and clean rereview](../Reviews/CHATBOOK_H2_NATIVE_LIFECYCLE_DESIGN_REVIEW_PASS3_2026_09_27.md).
All six additional P1/P2 findings are resolved and both review scopes are clean.
Full lifecycle gates remain unqualified; increment-1 database qualification is recorded below.

## Implementation handoff

The approved work is tracked in three dependent tasks: TASK-13261.4.1 (atomic
ownership), TASK-13261.4.2 (verified bytes and quota), and TASK-13261.4.3
(destructive integration and erasure recovery). The first is complete within its
database scope; its
[implementation record, qualification and rulings](../Reviews/CHATBOOK_H2_ATOMIC_OWNERSHIP_IMPLEMENTATION_REVIEW_2026_09_27.md)
retain the completed five-stage plan's results and archived execution evidence.
Increment2 byte/quota implementation follows
`IMPLEMENTATION_PLAN_native_fork_verified_storage_quota.md`; Tasks2–9 provide
the accepted internal increment-2 services at source
`6de7912bcaaa677d0252c95d188e1447f5ee73a7`. Real A lifecycle, B first provisioning
and retained-ready-A replay pass on both configured routes. Original Task9 and
whole-increment reviews plus the ONE final scoped review are complete: F1/P2
and F2/P3 addressed, SPEC/QUALITY PASS, zero new P1/P2/P3. SQLite native76/PG79;
damaged current catalogs refuse native admission while legacy reads remain.
The [byte/quota implementation record](../Reviews/CHATBOOK_H2_VERIFIED_STORAGE_QUOTA_IMPLEMENTATION_REVIEW_2026_09_27.md)
preserves exact evidence and limits. Broader H2/increment3 destructive/erasure
integration, Jobs, public fork/retention, rollout/cutover/frozen-context consumers,
deployed roles and UI/extension/Sync parity remain later gates.
