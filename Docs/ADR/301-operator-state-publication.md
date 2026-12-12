# ADR-301: Operator state publication and maintenance reads

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** Not backfilled
**Decision owner:** Backend maintainers, pending review
**Related task:** TASK-15721.1527, TASK-15721.1528, TASK-15721.1529
**Related spec/plan:** [Admin operations store path](../Design/admin_system_ops_store_path_20261029.md) and the linked task plans

## Decision

Keep the existing private JSON snapshot as the system of record, serialize writers with a native lock on a stable sidecar and let principal resolution read a versioned maintenance projection without taking the writer lock.

## Context

The store contains maintenance settings, incidents, feature flags and delivery history. An unreadable store previously looked empty to ordinary readers, and an interrupted write that left a blank file could be followed by an update based on defaults. A slow live writer could lose its exclusive marker to another worker. Principal resolution had to wait for the writer and decode unrelated history on every request.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Reclaim lock files by age | A live writer may hold the lock longer than any selected timeout. |
| Write maintenance state to a second file | Two replacements can disagree after an interruption. |
| Expire cached state on a timer | A worker can continue applying an old allowlist after publication. |

## Consequences

- Every writer must coordinate on the same stable sidecar. POSIX uses flock and Windows uses a native byte lock. The system log shares this lock protocol on its own sidecar. The operating system releases ownership when the process exits. The sidecar remains and must stay in place even when it looks old.
- Stop all old Windows workers before upgrading. The old exclusive-create protocol and the new native lock must never run together. Use local storage with native lock and atomic replacement support.
- The existing file location, schema and legacy webhook import stay intact. Ordinary updates validate the snapshot before applying changes, check the serialized size against the reader limit and use the existing owner-only staged file, sync and atomic replacement. Only a missing file is a first use. Restore a blank, unreadable or malformed file from a known good private copy while writers are stopped. Check the published state before retrying after a directory sync error because replacement may already have succeeded.
- Snapshot read failures reach the admin API as HTTP 503 without exposing file contents. The ordinary authentication guard retains its existing error policy, and strict preview checks still fail closed.
- Each worker caches only one maintenance projection. A file identity, size or timestamp change invalidates it. A request racing publication can use the complete previous snapshot, and the next request rechecks identity. Reads run off the request loop. A cold read still parses the bounded snapshot. Replace files atomically for any external recovery.
