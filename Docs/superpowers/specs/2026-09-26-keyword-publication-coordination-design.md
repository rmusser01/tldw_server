# Keyword Publication Coordination

Date: 2026-09-26
Revised: 2026-09-27, addressing all seven written-spec review findings.
Scope amendment: 2026-12-04, one verified PostgreSQL owner per publication.
Tracking: TASK-12020.50.2, under TASK-12020.50
Status: Written revision approved by the user on 2026-09-27.
Implementation planning is authorized; execution follows a reviewed plan.

Task 2 checkpoint: a narrowly scoped connection-control adjustment was approved
on 2026-09-27. Its [written addendum](2026-09-27-keyword-publication-connection-controls-addendum.md)
was approved after independent re-review. Task 2 implementation remains paused
until the resulting plan revision is reviewed. The parent contracts below remain
unchanged.

2026-09-28: the user changed the Python minimum to 3.12 and approved reassessing
the SQLite owner/binding blockers. The proposed
[owner-dispatch correction](2026-09-28-keyword-publication-owner-dispatch-design.md)
requires written review before production resumes. TASK-13393 separately aligns
operational server runtime policy; existing historical results are not rewritten.

## Purpose And Evidence

Publish local workspace topic metadata and keyword relationships atomically,
without racing keyword merge, deletion, history edits, or other keyword writers.
Use one shared-core coordination boundary, not a workspace-specific parallel
keyword model or an in-memory mutex.

The unpublished local tagging implementation passed 59 of 60 real-backend
contracts. The remaining PostgreSQL test reproduces a deadlock: tagging holds
the conversation and waits for a keyword; merge holds keywords and waits for
the conversation through relationship insertion. Weakening the conversation
lock alone leaves other keyword lock inversions and stale-set replacement.
The selected Sync compatibility suite passed 13 tests, but successful ready
workspace capture still needs explicit coverage. These are historical results,
not certification of the design below.

Verified integration constraints:

- `keyword_store.py::merge_keywords` migrates note, conversation, collection,
  and flashcard relationships in one transaction.
- `ChaChaNotes_DB.py::_manage_link` is not the only relationship writer.
  Flashcard tag replacement and organization Sync projection also write links.
- Organization Sync's guarded relationship path currently locks keyword before
  subject; its `before` callback runs after those locks.
- Workspace deletion currently claims its parent before nested child deletion.
  Hard deletion and subject deletion also affect keyword links through cascades.
- Keyword creation, flashcard resolution, and Sync upsert can restore a deleted
  source without distinguishing a merge tombstone from ordinary deletion.
- PostgreSQL selected-owner predicates use `client_id`; SQLite `client_id` is a
  device label, not an authorization or isolation boundary.
- Existing nested ChaCha transactions join the outer transaction. They do not
  independently roll back partial writes when an exception is caught inside it.

## Scope

Include the smallest coherent set of writers that can overlap the keyword
graph: identity mutations, merge, complete replacement, individual links,
direct projection, and subject lifecycle operations affecting those links.
Keep existing store modules and authorization checks; introduce a private
coordination primitive in the ChaCha DB layer rather than a new public API.

Exclude new scheduler/Jobs semantics, model computation, clustering aggregate
publication, full Sync authority/publication certification, cross-database
atomicity, new workspace routes, and route enablement. Existing global behavior
is a compatibility requirement, not a new atomicity claim.

Sync projection participation is included. Redesigning Sync authority is not.
If the participation audit uncovers an unavoidable authority redesign, stop and
split that dependency into a separately approved task before claiming coverage.

## Admission And Ownership

One private admission boundary belongs to the current managed product DB
transaction. It must be acquired before participating row locks or mutations.
It is coordination only: callers still enforce existing authorization, owner,
scope, deletion, version, and system-operation policies.

PostgreSQL admission uses a transaction advisory lock. The stable key derives
from the fixed domain namespace `tldw:chacha:keyword-publication`, the actual
product table schema namespace,
and the verified storage owner. PostgreSQL already isolates advisory locks by
database. Do not use process IDs, connection IDs, device IDs, credentials,
caller-supplied unchecked owner values, or a DSN string as lock identity.
All writers addressing the same schema and owner derive the same key. Distinct
schema/owner inputs use distinct identities before hashing; a hash collision
may conservatively serialize writers but must never grant access. The namespace
is not an application, schema-migration, or protocol version and must remain
stable across compatible releases. A key-algorithm or namespace change requires
a coordinated writer stop/cutover, not a unilateral new version suffix.

SQLite uses its existing per-file `BEGIN IMMEDIATE` writer serialization; no
additional device-scoped mutex or owner filter is introduced. Two device labels
using the same file still serialize. PostgreSQL publication guards for distinct,
noncolliding keys do not block one another. This is not a guarantee that whole
transactions avoid other shared locks. SQLite writers sharing a file serialize.

Each PostgreSQL publication transaction admits exactly one verified storage
owner, matching the checkout's authenticated storage binding and existing RLS
scope. Duplicate hints for that owner collapse to one key. Unknown, mismatched,
or distinct additional owners are rejected before the body; request values,
admin flags, lock keys, and accepted Sync metadata do not grant authority.
The SQLite per-file contract is unchanged.

Atomic publication for distinct owners on one PostgreSQL transaction is not
part of this slice. Do not split an atomic operation across transactions to
work around this boundary. A future caller that requires it needs a separately
approved authority design, including explicit grants and database enforcement.
The requester approved the single-owner acceptance scope on 2026-12-04.
ADR required: no. This scopes the feature to the existing per-owner backend
and checkout ownership ([ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md),
[ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md)),
without changing authorization or the native settlement rule in
[ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md).

## Transaction Contract

There are two explicit private entry contracts, implemented in the existing DB
layer:

- **Owner entry:** reject any pre-existing unadmitted transaction, including raw,
  native backend, and ordinary managed transactions. Entry creates a fresh
  managed transaction generation and acquires its guards before participating
  locks or writes. A caller may not upgrade an existing transaction by asserting
  it has not written yet. Composed operations must use owner entry instead of
  starting an ordinary transaction and admitting themselves later.
- **Admitted join:** require the current managed connection, transaction
  generation, and the same verified owner on PostgreSQL. A nested helper may
  only join guards already held; it cannot add another owner or infer admission from
  `in_transaction`, nesting depth, or the presence of a connection.

Top-level tagging has a separate preflight phase, not a publication transaction.
It rejects borrowed work before its own reads, pins the operation connection,
and uses a read-only transaction it owns for the input snapshot. It closes that
read-only transaction before computing tags. Owner entry then rechecks the
connection is transaction-free and starts fresh publication. Neither phase may
adopt or settle another caller's raw/native/implicit transaction. Snapshot
versions are validated again after publication admission.

Participating mutation helpers either own a fresh entry when no
transaction exists or require an admitted join when composed. They never commit,
roll back, or release the outer caller's transaction independently. Rejected
entry/join leaves existing pending work unchanged.

Admission state is bound to the transaction generation and connection, not just
the DB object or thread. Clear it after commit, rollback, failed acquisition,
and connection disposal. Do not reuse a token after transaction restart or
savepoint rollback that releases its guard. No new generic savepoint framework
is required; unsupported savepoint composition rejects before mutation.

Strict publication failures must propagate to the transaction owner. They may
be translated into a user-facing result only after owner rollback. For nested
callers, do not convert an error into a success-like return inside an outer
transaction that might commit partial work. A rejected borrowed caller's
pending work must remain untouched.

A strict failure after mutation marks the admitted transaction rollback-only.
If a composed caller catches that failure, owner exit still rolls back and
reports failure instead of committing. Scope this safeguard to participating
publication transactions; do not redesign every legacy transaction caller.
Clear the failure state with the admission generation, not on nested helper exit.

## Lock Order

The subject-first product order for tagging, replacement, relationship, and
lifecycle operations is:

1. Verified managed transaction and owner admission.
2. Existing workspace parent fence, when applicable.
3. Subject rows, in deterministic order for multi-subject operations.
4. Keyword identity locks and keyword rows, with deterministic row-ID ordering.
5. Relationship rows and mutations.

Owner admission serializes cooperating same-owner writers; deterministic row
ordering still reduces exposure to other existing DB paths. Retain current
row-lock strengths rather than relying on `NO KEY UPDATE` as the repair.
Merge has an explicit exception: after owner admission it retains sorted
keyword locks followed by bulk relationship/FK work. It does not acquire every
subject row first, and PostgreSQL's implicit FK locks in a bulk insert are not
claimed to follow deterministic subject order. All overlapping keyword graph
writers must therefore share admission before their subordinate locks. Do not
describe the merge path as a universal subject-first lock-order guarantee.

Sync retains its existing durable authority/materialization guard before
product admission. Local product mutations must never acquire Sync authority
while holding the product guard. A callback that runs after subject/keyword
locking is too late. Existing dataset/schema authority fences must be included
in a concrete caller lock-order ledger before implementation; no participating
path may reverse an authority-to-product edge.

## Required Writer Membership

| Writer family | Required admission point |
| --- | --- |
| Local workspace auto-tag and manual watermark | Before workspace parent/conversation locks; metadata and full keyword replacement share the transaction. |
| Keyword add, rename, ordinary restore, soft/hard delete, merge | Before identity lookup/locking or mutation; merge holds admission through every migrated link and source tombstone. |
| Conversation, note, collection keyword link/unlink and replacement | At the outer operation before subject locking; lower helpers assert joined admission. |
| Flashcard creation/update/tag replacement | Before card/deck or keyword locks when the operation touches tags; direct SQL paths participate. |
| Organization Sync resources and relationships | Inside the existing authority flow, before product identity/subject/relationship locking and projection. |
| Sync subject lifecycle/scope projection | Before product changes affecting active links, ownership, or subject availability. |
| Local subject delete/restore and workspace cascade | Before the outer parent/subject claim; cascading children join the same admitted transaction. |
| Import, clone, bootstrap, graph actions and other bulk callers | Audit outer composition; admit before the first overlapping mutation, or explicitly document a proven isolated phase. |

The implementation plan must list actual entrypoints and callers, including
direct SQL and FK cascades. A family name or a guard only in `_manage_link` is
not evidence of complete participation. Schema migrations require separate
schema coordination and are not made safe by the runtime guard.

## Identity And Replacement Semantics

Admission does not fix stale computed input by itself. After admission, re-read
the current relationship set and keyword identities. Recheck parent state,
owner, scope, conversation/history versions, and manual override before writes.
Do not calculate removals from a pre-admission relationship snapshot.

Use the existing merge-survivor resolver rather than duplicating merge-chain
logic. Validate ownership at every hop; missing, cyclic, deleted-without-survivor,
or changed identities must not become fabricated active keywords.

Operation intent determines behavior:

- A local relationship command explicitly addressing a merged source resolves
  its verified active survivor, retaining existing version/precondition policy.
  This rule does not retarget an already-accepted Sync envelope.
- Explicit rename or restore of a merged source conflicts; it does not clear
  `merged_into_sync_id`. Ordinary soft-deleted identities retain their existing
  explicit/legacy restoration semantics when they are not merge tombstones.
- Text-based automatic tagging and local ensure-keyword paths inspect matching
  tombstones and resolve a valid survivor instead of reactivating the source.
  Return the actual surviving IDs/text for relationship results.
- A Sync-aware command may resolve a survivor before constructing a new
  envelope, after existing Sync authority/preflight. Release any product
  admission before entering durable envelope creation; resolution is not an
  atomic reservation. Construct the envelope object ID, payload, and hashes
  from the resolved identity. Projection still revalidates and may conflict.
- Accepted Sync replay preserves the original object ID, keyword reference,
  payload hash, and base-state preconditions. A merged reference that would
  require retargeting conflicts; it is not silently rewritten. Already-applied
  replay keeps its existing idempotent status and does not mutate the product.
- Canonical restoration of a merged source raises a specific, sanitized
  merge-identity conflict through the product transaction. After product
  rollback, the materializer maps that typed conflict to
  `MaterializationResult(status="conflict")`, `apply_status="conflict"`, and
  stable reason `keyword_merged`. Apply this mapping to merged-reference replay
  conflicts too. It must not fall through the generic projection-error path
  that currently records `failed`, nor mark the envelope applied/superseded.
  Do not mutate its immutable payload or advance its applied object state.
- Purged or invalid merge chains produce an explicit conflict; do not create a
  new identity as a fallback for a known merged source.

Resolve the complete desired set before applying link differences, then
deduplicate by active survivor ID, not merely requested text. Several aliases
or a source plus its target can identify the same keyword. Link it once and
do not treat its duplicate input as a strict false-return failure. Preserve
first-occurrence order for supplied tag lists; return actual canonical survivor
names/IDs where the existing result format exposes them, not merged-source
aliases presented as active keywords. This does not weaken other strict errors.

### Flashcard Mirrors

For new tag writes and keyword identity mutations affecting flashcards,
`tags_json` is a materialized mirror of active keyword relationships, not a
second authority. Update the relationships and mirrors in the same admitted
product transaction. Merge updates affected source/target-linked cards; rename,
deletion, and restoration update cards whose visible keyword identity set changes.
Maintain normal card version, timestamp, and change-log behavior. A mirror
failure rolls back the operation rather than leaving new divergent state.

For an explicit tag list, mirror canonical survivor names in first-occurrence
survivor-ID order. For identity mutations, retain the relative order of existing
surviving IDs; substitute the target at the source position if the target was
not already present, otherwise retain its existing position. Rename changes
the display name without reordering the ID. Remove inactive identities and
deduplicate by ID. Missing/unmappable legacy ordering falls back to canonical
name ordering with ID as tie-breaker for the affected card. Readers must not
restore stale tags from the old JSON mirror.

Only rows touched by these operations are reconciled. No historical scan,
global repair job, new mirror schema, or migration backfill belongs to this slice.

## Contention And Failure Handling

PostgreSQL guard acquisition has a five-second lock-wait budget. Preserve a
stricter existing lock timeout, apply the budget transaction-locally, and restore
the prior setting after successful acquisition. Do not alter session defaults
or replace a caller's statement deadline. SQLite retains the existing configured
busy budget; no retry loop extends it indefinitely.

The PostgreSQL backend intentionally redacts driver diagnostics and drops their
exception chain. Preserve that security boundary. At its existing driver-error
classification point, add a sanitized `DatabaseError` subtype for SQLSTATE
`55P03` lock-wait failure, following the existing uniqueness/authorization
subtype pattern. Do not expose raw driver text, query parameters, diagnostics,
or exception chaining. Ordinary DB errors, deadlocks, and statement deadline or
cancellation errors must not be misclassified as guard contention.

The admission boundary translates that typed lock error to coordination-busy
only when it arose during guard acquisition. A later row-lock timeout remains
an operation DB failure unless an existing caller already defines a different
policy. A busy guard rolls back the owned publication and maps through the
existing domain conflict handler with a stable coordination-busy reason. Local
tagging reports `publication_busy`, not updated. SQLite classifies its admission
busy failure using structured SQLite error codes, not message matching. Sync
preserves existing retryable materialization reporting for contention and never
marks an unapplied envelope successful. Semantic `keyword_merged` conflict is
distinct from retryable contention.

No retries inside an aborted transaction. Optional bounded retries, if an
existing caller already owns them, restart the complete transaction and reread
all preconditions. Do not introduce automatic replay of arbitrary callbacks.
Logs omit document content, credentials, and raw owner-derived lock keys.

## Local Tagging Integration

Compute candidate tags outside the write transaction. Capture the input
conversation/history versions and desired identity intent. Publication then
enters admission, fences parent and conversation, validates the snapshot, and
updates topic metadata plus complete local keyword relationships atomically.

Manual override updates only the watermark under the same fence. Eligibility
and no-message exits retain existing readiness behavior. Keep active-Sync
canonical capture rather than diverting it into local-only writes. Review the
unpublished owner/parent preflight expansion and add successful ready-workspace
capture coverage before claiming compatibility.

Schedule optional clustering only after successful owner commit. Trigger failure
cannot reverse durable tagging success. Cluster aggregate publication remains
uncertified and must not be described as covered by this guard.

## Verification And Acceptance

Use official isolated SQLite/PostgreSQL fixtures. PostgreSQL unavailability is
not parity evidence. Test behaviors with independent connections and include a
cross-process case to prove this is not Python-local synchronization.

Required contracts:

- Merge-first tagging waits before parent/conversation admission, then reads the
  committed merge state; tagging-first merge waits and then migrates its links.
- Commit and rollback variants for merge, deletion, concurrent tagging, keyword
  identity mutation, direct flashcard writes, and Sync projection.
- Relationship replacement does not lose desired links or resurrect merged
  sources after merge/rename/deletion wins admission.
- Alias/source/target inputs resolving to one ID produce one link and canonical
  results without false strict failure. Tag ordering remains compatible.
- Ordinary restore remains supported; merge tombstones, invalid chains,
  cross-owner chains, and cycles cannot be restored implicitly.
- Metadata, relationship, mirror, and actual driver-commit faults do not leave
  partial local publication or successful results.
- Flashcard tag, merge, rename, deletion, and restore update touched mirrors
  atomically; mirror faults roll back and untouched historical rows stay intact.
- Native/raw/late nested callers retain pending work; admitted nesting works;
  swallowed strict failures still prevent owner commit;
  failure/commit/rollback/connection reuse cannot leak admission state.
- Guard timeout is bounded and leaves no partial writes; shorter pre-existing
  deadlines are preserved. The actual redacting backend emits only the sanitized
  lock-error type; no sensitive cause/details escape. Statement cancellation,
  deadlock, generic DB failure, and post-admission lock timeout do not masquerade
  as guard-busy results. Distinct noncolliding PostgreSQL keys do not block one
  another through publication admission; forced collisions serialize safely.
- SQLite same-file different device labels still serialize without new owner
  rejection; existing schema and identity normalization behavior is preserved.
- Ready-workspace canonical Sync capture and non-ready eligibility/manual exits
  retain their intended contract; no reverse Sync/product lock edge is allowed.
- Merged-reference/restore conflicts retain accepted Sync payload/object hashes,
  record conflict after product rollback, and do not advance applied state.
  Already-applied replay remains idempotent; pre-envelope resolution still
  revalidates at projection after a competing merge.
- History edits/deletes and manual topic changes race publication on independent
  connections, not only through same-thread injected mutations.

Replace the current deadlock reproducer's circular test barrier with observable
admission-order assertions. Do not skip it or preserve a barrier that times out
when a correct writer waits before acquiring its conversation lock.

Completion requires a reviewed caller/lock-order ledger, focused race matrix,
affected store/API/Sync/global regressions, touched-scope lint and Bandit, shard
coverage, and explicit documentation of remaining uncertified work. No full
workspace acceptance, CI success, or merge readiness claim follows from this
slice alone. Owned-workspace routes stay disabled. The PR human-authored Change
summary gate remains unchanged.

## Deployment Compatibility

The guard cannot coordinate an old process that does not acquire it. Initial
deployment requires stopping/draining every old writer against the affected
product DB: API workers, Jobs/Scheduler/background workers, Sync materializers,
and import/maintenance clients. Deploy the complete participating writer set
together and restart only guarded versions after existing write transactions
finish. An unguarded offline writer must not be brought back against that DB.
This slice does not promise mixed guarded/unguarded rolling-upgrade safety.

Keep lock-key derivation stable across compatible releases. Changing it requires
the same coordinated stop/cutover; do not add a new key version while old keys
can still be in use. Keep a rollout checklist of writer entrypoints and running
versions. No distributed deployment controller is introduced. Tests cover stable
keys, alias/schema resolution, same-owner deduplication, refusal of extra
owners, independent noncolliding lock keys, and safe hash collisions.

## Delivery Boundaries

Plan incremental reviewable stages: admission and transaction contracts;
overlapping writer participation plus identity semantics; integration of local
tagging; final race/regression verification and documentation. Preserve current
unpublished work and the known failing regression until the replacement is
verified. Do not publish an intermediate helper-only or weaker-lock fix.

Design self-review checks scope consistency, every writer's admission point,
Sync lock ordering, ordinary versus merge restoration, bounded waiting,
transaction cleanup, mirror/result semantics, coordinated rollout, and tests
that permit correct serialization. Written-spec
approval precedes implementation planning.

## Written-Spec Review Resolution

All seven findings from the 2026-09-27 review are addressed in this revision:

1. Redacting backend contention classification uses a sanitized subtype.
2. Local survivor resolution is distinct from immutable Sync replay and typed
   semantic conflict reporting after product rollback.
3. Fresh owner entry and admitted join reject unadmitted transaction upgrades.
4. Desired keywords deduplicate by survivor ID with canonical result semantics.
5. Newly touched flashcard mirrors are maintained transactionally, not deferred.
6. Stable guard identity and coordinated old-writer cutover are explicit.
7. Concurrency claims are qualified; merge's FK lock-order exception is explicit.

This is a specification change, not implementation or certification of the
still-unpublished local tagging patch.
