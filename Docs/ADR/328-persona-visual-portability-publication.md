# ADR-328: Register Persona visual portability before publishing to Jobs

**Status:** Proposed
**Date:** 2026-12-14
**Decision owner:** Persona maintainers
**Related tasks:** TASK-15721.3608 and TASK-15721.3609
**Backfilled from:** not backfilled
**Related spec/plan:** N/A (tracked in TASK-15721.3608 and TASK-15721.3609)

## Decision

Reserve each Persona visual export, import preview or import commit in the owner's portability repository before admitting work to Jobs. Both the publisher and the worker can attach the Jobs ID to the same reservation.

## Context

An immediately dispatched export or import can reach a different process before its API call returns. The Jobs database and SQLite ChaCha database cannot share a transaction. Previously, a retry could insert a second operation after Jobs had already returned the first job. Preview uploads also left private data behind on admission errors.

## Protocol

1. Derive the operation UUID from the existing owner-scoped Jobs idempotency key. Preserve the supplied request ID. If a commit omits that ID, use the preview ID together with the existing commit settings digest. An export without a request ID still represents a fresh request.
2. In one short SQLite transaction, reuse or create a portability row at the `publishing` stage. For a new preview, insert its archive reference in that same transaction. The temporary Jobs reference is `pending:<operation UUID>`.
3. After commit, submit the stable operation ID in the job payload. Bind the Jobs ID and any preview reference together. Attaching the same ID again preserves worker progress. Legacy jobs without the new identity continue to use their existing numeric association.
4. If the Jobs response is lost, check the worker's binding and the exact Jobs receipt. A repeated export or commit can finish an interrupted publication with the original request. A worker can finish the binding itself if the publisher stops after acceptance.
5. Close the upload and remove an incomplete archive on failure or cancellation. If admission fails, remove staging only after withdrawing an unbound preview or rolling back its creation. If the receipt lookup itself fails, keep the reservation and upload available to a worker until acceptance can be determined. Once a worker binds a preview, the normal lifecycle, including explicit deletion, owns the archive.

## Alternatives considered

| Approach | Reason for declining |
| --- | --- |
| Retry a missing operation in the worker | A stopped producer might never create the operation. |
| Keep a database transaction open while enqueueing | A worker on a separate connection could neither see the reservation nor acquire the write lock. |
| Always remove an upload after any publishing error | Jobs might already have accepted the task. |

## Consequences

[ADR-003](003-jobs-vs-scheduler-default.md) and [ADR-058](058-jobs-completion-row-identity.md) continue to govern Jobs ownership and completion. This protocol covers publication and uses the existing SQLite-only Persona portability repository. Jobs may use SQLite or PostgreSQL. A failed export or commit remains resumable under its original request identity. This does not add a sweeper for abrupt process loss before admission or replay side effects of an already executed import.
