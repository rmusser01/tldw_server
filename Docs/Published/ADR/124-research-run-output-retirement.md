# ADR-124 Research run output retirement

**Status** Proposed
**Date** 2026-12-02
**Related task** TASK-15721.2391

## Decision

A Research run deletion transfers its manifest and configured output root to an owner-scoped SQLite cleanup record in the same transaction that deletes the run. The HTTP handler reports success after physical cleanup and receipt removal. A filesystem failure returns HTTP 503 with `research_output_cleanup_pending`. The same authenticated DELETE resumes from the receipt after a restart.

## Context

Research workers publish immutable files before registering them. Old releases also wrote unversioned files and used the server-generated run ID as a directory name. A database-only cascade loses the information needed to reclaim these files. A stored path can refer to a shared input or a file outside the run's directories.

## Alternatives considered

Unlinking before committing the cascade can leave live manifests pointing to missing bytes. Deleting directory trees indiscriminately would remove unrelated files. A lease-based cleanup service would add a second execution system for a synchronous operation that already has an authenticated retry.

## Consequences

A shared native file lock orders each run's writer and cleanup across processes. Stable lock files are sharded into a maximum of 256 per Research database. Once deletion commits, delayed writers see an absent run before installing bytes. After an interrupted publication, cleanup recognizes the worker's versioned and staging file names in its private directory.

Cleanup reads bounded pages and validates historical manifest paths against the two known directory layouts. A file still referenced by another run keeps a durable receipt identifying its original private directory. Deleting the last referencing run discharges that receipt. Reference checks and the corresponding unlinks share a bounded SQLite transaction with other registrations. Unrelated directory entries and external inputs survive. An empty private run directory is removed. After successful cleanup, further DELETE requests use the existing missing-run response. The existing hard-delete semantics remain in effect. All writers sharing an output store must use this protocol before relying on its writer fence.
