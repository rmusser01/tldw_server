# ADR-343: Coordinate admin bundle operations through the backup root

**Status:** Proposed
**Date:** 2026-12-12
**Backfilled from:** not backfilled
**Decision owner:** Server maintainers, pending review
**Related task:** TASK-15721.1526
**Related spec/plan:** TASK-15721.1526 implementation notes

## Decision

Use nonblocking platform file locks in the deployment's shared backup root to claim every affected database and reserve one successful-operation quota slot for each admin bundle export or restore.

## Context

An export can capture inconsistent data if another process restores a subset of its databases. Concurrent restores also undermine the safety snapshots used for rollback. Process-local windows let a worker change reset a caller's hourly quota. The backup root is already shared by bundle producers and consumers and survives replacement of the databases they restore.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| One lock for the deployment | Independent users and databases would block each other. |
| Store claims inside AuthNZ | A restore can replace the coordination database itself. |
| Expiring leases | A stalled restore could lose its claim while still able to write. |

## Consequences

- All participating workers must see the same trusted, writable `TLDW_DB_BACKUP_PATH`, canonical target paths, coherent file timestamps and native exclusive file locks. Deploy all workers together. Separate backup roots and filesystems without reliable locking cannot coordinate these operations.
- Keep `.bundle-admission` intact during operation. Locks persist as files, and the OS releases ownership when a worker exits. Never unlink a live lock. Deleting the success markers resets the quota history.
- SQLite claims use hashed canonical paths, including the resolved user scope. PostgreSQL exports and AuthNZ operations share one deployment claim when they target PostgreSQL. [ADR-079](079-explicit-postgresql-database-recovery-scope.md) continues to require offline whole-database recovery.
- Hold claims through publication or through safety snapshots, restore and rollback. A conflicting operation receives HTTP 409. A disjoint operation can proceed if its administrator still has a free slot for that operation type.
- Each administrator has five slots per operation type. A slot records its completion time on success and becomes available an hour later. Full windows return HTTP 429 and `Retry-After`. Failed operations and previews leave the window unchanged. If all remaining slots are in flight, return HTTP 409.
- A crash releases ownership without undoing earlier database writes. A crash between a successful side effect and its completion marker can leave that operation uncounted. Claims cover bundle operations only, so ordinary clients and standalone database tools still need separate coordination.
