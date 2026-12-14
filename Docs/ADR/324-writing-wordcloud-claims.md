# ADR-324: Claim writing wordclouds per owner and recover on resubmission

**Status:** Proposed
**Date:** 2026-12-14
**Decision owner:** Writing maintainers
**Related tasks:** TASK-15721.3596 and TASK-15721.3597
**Related design:** [Writing Wordclouds](../Design/Writing_Wordclouds.md)

## Decision

Keep the public input hash stable and grant one request permission to compute by inserting the owner's row or conditionally renewing an expired or failed attempt.

## Context

A request can finish between another request's cache lookup and insert. An unconditional upsert can then erase the result. A process restart also loses the background task and the original text. The cache retains only options, length, state and computed results. On shared PostgreSQL the original digest alone occupies a global primary key.

## Alternatives considered

| Option | Reason for declining |
| --- | --- |
| Serialize requests with a process lock | Multiple processes can still claim the same work. |
| Move work into durable Jobs | Restarting without a resubmission would require persisting source text or a reference to it. |
| Change the public hash | Clients would lose their existing polling IDs. |

## Consequences

The per-user SQLite database keeps its original keys. New shared PostgreSQL rows use the authenticated ChaCha client ID followed by a colon and the digest. Reads and updates require the owning client ID and continue to recognize that owner's historical digest-only key. These choices follow [ADR-020](020-db-management-per-user-paths-and-content-backend.md). FastAPI background work remains part of the HTTP response covered by [ADR-080](080-chacha-postgres-checkouts-owned-by-entry-points.md).

Each attempt advances the existing UTC `last_modified` value. Moving from queued to running and publishing either outcome require both the expected state and version. A later submission can retry a failed attempt immediately and can take over a queued or running attempt after five minutes. A losing request reads the current row once without retrying it. After a long pause two workers may briefly compute the same input, but the older worker cannot replace the newer result. Deployments should keep worker clocks synchronized.

Recovery requires the client to resubmit identical text and options. Polling alone does not restart a job. No source-text column or background scanner is added.
