# ADR-330 — Sandbox admission and execution ownership

**Status:** Proposed
**Date:** 2026-12-14
**Backfilled from:** Not backfilled
**Decision owner:** Sandbox maintainers, pending review
**Related tasks:** TASK-15721.1717 and TASK-15721.1719
**Related plan:** Implementation stages in both Backlog records

## Decision

The shared Sandbox store decides admission and owns the final execution outcome. A process may publish a result only after its conditional write succeeds.

## Context

Several API processes can share a queue. Two callers could each see the last free slot or independently resolve the same idempotency key. A worker can also finish while another process is asking it to stop. The [runtime boundary](../Sandbox/sandbox-architecture-doctrine.md) leaves Python responsible for both lifecycle decisions. [ADR-010](010-sandbox-vz-runtime-ownership.md) continues to govern the VZ runtime.

## Admission

Check the endpoint, owner, key and request fingerprint inside the same transaction that creates the object and records the replay response. For runs, expire unclaimed waiting work, count the global and scoped queue slots, and insert the queue row in that transaction. A matching replay returns the committed object without another dispatch. A live key without an object is an error.

SQLite takes the writer lock before reading. PostgreSQL serializes admissions with a transaction advisory lock because a global limit spans owners. In memory the store lock covers the decision and rollback. Local queue indexes and session workspaces follow commit.

## Execution and cancellation

A run can leave the queue for execution once. The run ID and the worker instance UUID identify that execution. The store checks the current owner and lease under a row or writer lock. A terminal transition is final. Only the successful writer may publish runner artifacts or completion audit events.

Queued cancellation can finish immediately. For a claimed active execution the store records a stop request. The API can report `cancelled=false` with `message=cancellation_requested` while the owning worker is still stopping the runtime. The worker checks requests on its heartbeat and also asks the runtime to stop if renewal fails. A confirmed stop or observed exit can release the slot. Losing a lease alone leaves capacity reserved. Real Firecracker execution remains subject to its existing preflight.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Protect admission with a process lock | Other processes could admit another caller against the same slot. |
| Free an active slot on lease expiry | The backend could still be executing. |
| Store artifacts before writing the outcome | A canceled worker could leave visible output. |

## Consequences

Admissions serialize briefly across users. A remote request can wait until the next heartbeat. A worker that disappears with a live backend requires reconciliation and evidence of termination. Result persistence and artifact storage are separate operations, so a later storage failure can leave a terminal result without artifacts. No schema migration is needed.
