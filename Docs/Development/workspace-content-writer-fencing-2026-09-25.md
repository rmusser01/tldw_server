# Workspace content writer fencing

Local checkpoint, 2026-12-14. TASK-12020.50.2. This is not authorization to
enable owned Workspace routes. See the [implementation and verification plan](../superpowers/plans/2026-09-27-keyword-publication-coordination.md)
and [writer inventory](keyword-publication-writer-ledger-2026-09-27.md).
No new ADR: [ADR-080](../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md)
governs checkout ownership and [ADR-319](../ADR/319-keyword-publication-native-owner-dispatch.md)
governs native dispatch and settlement.

## Writing local content

Start `db._keyword_publication()` at the entry point **before** the first
subject, keyword, membership or mirror mutation/lock. Nested operations on
the same admitted checkout join the owner. Ordinary transaction depth, a
savepoint, or an externally acquired connection is not admission. Never
promote a borrowed transaction, commit it, or roll it back. Finish the
caller's work separately and retry from a fresh snapshot. An inner failure
can make the whole publication rollback-only even when caught.

- SQLite coordinates all device labels in one database file with
  `BEGIN IMMEDIATE`. A fixed owner-only FTS5 checkpoint flushes pending
  index work before settlement. It is not a caller savepoint or a commit.
- PostgreSQL requires one verified owner per transaction. The physical
  `app.current_user_id` must match on admission and again before commit.
  Ordinary driver operations exclude attachment until they return. No pool
  bookkeeping lock spans driver I/O. Dataset selection does not change owner.
- Resolve the actual schema of the participating relations, then take
  `note_task_scope_authority` in SHARE mode before the transaction advisory
  lock. Admission has a shared five-second wait budget, respecting a shorter
  configured PostgreSQL timeout and restoring it for subsequent row locks.
  A later row timeout is not an admission timeout.
- The stable advisory key is BLAKE2b (8 bytes) over compact ASCII-escaped
  JSON `["tldw:chacha:keyword-publication",schema,owner]`, split into two
  big-endian signed int32 values. PostgreSQL scopes locks to the database.
  Collisions serialize extra work. Do not salt, version or change this
  namespace during a rolling deployment.
- Authorized local links and replacement sets follow merged aliases to the
  live survivor before computing differences by ID. Never restore the merged
  source. A keyword merge takes sorted keyword locks under admission before
  migrating memberships and affected card mirrors. This is not a historical
  mirror backfill.

Local Workspace tagging releases owned preflight reads before computing,
then checks parent availability before conversation identity, history,
manual override and version under publication. Topic metadata, watermark
and keyword changes settle together. Trigger clustering only after commit.
On stale input recompute; on `publication_busy` let the caller decide whether
to retry from fresh state. A confirmed commit followed by checkout cleanup
failure is **not** a failed write. For an unknown outcome, verify durable
state independently before considering replay.

## Limits of the guarantee

Local global conversations publish metadata and tags together without a
Workspace parent lock. Optional tag reconciliation after a saved note or
clip is a separate effect, not a single cross-service commit.
Do not infer tag success from note durability. Clip indexing outbox work
belongs to the local clip write; optional attachments and folders do not.

Active Sync owns canonical capture before product projection. Never rewrite
an accepted Sync reference to a local survivor. A local redirect conflicting
with canonical identity must surface as a semantic conflict.

A native Workspace chat cannot be a personal-dataset parent. The
[proposed server-only profile](../ADR/320-workspace-tag-capture.md) is opt-in:
trusted server code calls `enroll_workspace_tags(service, user_id=..., workspace_id=...)`
for an authorized owner. It does not change the default profile. Without that
enrollment, active personal Sync cannot tag a Workspace chat and the worker
does not advance the watermark. Without either authority the existing local
path applies. Manual watermark-only updates do not require enrollment.

On rejection before durable append, check Workspace access and enrollment.
After acceptance, inspect group apply status: previously applied steps stand.
Retry the unchanged input to resume the group. Do not copy the parent into a
personal dataset, replay a stale group against a replacement chat or treat
a missing watermark as proof that no links were written. Stop for reconciliation
if the original chat or history has changed. No routes are enabled by this
checkpoint. External SQL and old writers do not participate automatically.

Personal organization bootstrap excludes Workspace conversation links. For
adopted keyword parents, capture checks the native version and name under
publication admission. Never restore a deleted keyword or reverse a rename
to settle a pending group. Older unversioned steps can confirm an exact live
match only. If missing or different, stop and reconcile the group. SQLite
writer labels may differ within the verified owner's file; PostgreSQL checks
the owner on the locked rows.

## Coordinated deployment and rollback

1. Inventory every writer to the affected databases: HTTP/WebSocket servers,
   MCP, background and Jobs workers, scheduled tasks, Sync projectors,
   enrichment, clone/deletion, imports, CLIs and maintenance processes.
   Pause intake and retries across **all** replicas before draining.
2. Finish or abort in-flight units at their owning boundaries. Verify no
   older writer, lingering checkout or pending transaction can issue writes.
   Record durable queue positions and take a restorable database backup.
3. Install one compatible revision everywhere. Restart all pools and workers
   with intake still paused. Never mix old and new writers or reuse native
   handles across a process boundary.
4. Against disposable test data, verify publication, rollback, merged links,
   mirror consistency, contention and deletion on each deployed backend.
   Check owner isolation and Sync authority. Resume intake only when all
   writers pass; monitor busy, stale, cleanup and unknown-outcome reports.
5. To roll back, stop intake and drain every writer again. Reconcile unknown
   outcomes, verify database compatibility with the previous release and
   restart the entire writer set together. Do not replay confirmed commits.

## Evidence

The plan records the per-suite results, skips and outstanding gates. Task 8
ran 205 distinct passing cases with two SQLite-specific checks excluded on
PostgreSQL; 61 repeated races are not additional coverage. Task 9 adds
independent review regressions for retained native handles, owner changes,
chat history replacement, local alias reconciliation, MCP version checks
and tag readback. The plan, not the inventory's historical line numbers,
is the current acceptance record.
