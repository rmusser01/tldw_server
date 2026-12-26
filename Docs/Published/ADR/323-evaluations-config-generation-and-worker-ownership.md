# ADR-323: Evaluations configuration generations and worker ownership

**Status:** Proposed
**Date:** 2026-12-11
**Related task:** TASK-16439
**Source:** [Stage 2 proposal](https://github.com/rmusser01/tldw_server/blob/92bfcda5ec4191c8463b360442d599fd3f4136f7/Docs/ADR/108-evaluations-config-generation-and-worker-ownership.md)

## Context

Cancelling an awaiting coroutine does not stop a SQLite thread. An older write can complete after a renewal, and an in-memory TTL can conceal a tighter entitlement in another process.

## Decision

Use the existing per-user SQLite file and a separate generation ledger. Managed initialization backfills grants at zero. A direct upgrade reserves a monotonic token for ten seconds. Only the latest unexpired token can commit once. The complete grant and applied generation commit together. Lazy creation and FREE reset recheck under the writer lock and reserve and apply in one transaction. They wait for a pending explicit writer rather than displacing it. Abandoned reservations expire; a late writer cannot use them.

Read the full committed snapshot instead of retaining a second entitlement cache. The token-only alternative already needs a database read. Never substitute stale data on error. Usage accounting, PostgreSQL CRUD and profile quota authority (ADR-064) are unchanged. No cross-database atomicity is implied.

Use at most eight mutation children per process, a five-second operation deadline and a 200 ms SQLite busy timeout. Reject saturation. Terminate, then kill and reap on timeout or cancellation. An unconfirmed reap or lost cleanup task invalidates readiness and exits the owner with status 70. Treat a lost acknowledgement as an unknown result: read the store before deciding on any new mutation.

## Deployment and rollback

Stop and drain **all** old writers before upgrading. Back up the stores, use the managed schema lifecycle, and start only the new version. Require supervision that kills the whole process group or container on owner exit, including status 70; parent exit alone does not reap descendants. Do not deploy under a supervisor that restarts only the parent. Check for surviving children before restart. For rollback stop all writers again, reconcile the grants and ledger from the same snapshot, and never run mixed versions. Old writers bypass the fence.

## Consequences

Process startup and contention add latency on writes; reads do not spawn processes. This replaces the draft's token-only cache check and two-child implicit write. A bounded wait can fail during contention. Profile startup discovery and typed profile effects remain separate work.
