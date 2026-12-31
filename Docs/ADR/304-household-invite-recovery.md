# ADR-304: Recover a household invite by its reserved account UUID

**Status:** Proposed
**Date:** 2026-12-12
**Backfilled from:** not backfilled
**Decision owner:** Family wizard and AuthNZ maintainers
**Related task:** TASK-15721.1386
**Related spec/plan:** [Household invite task](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-15721.1386%20-%20Make-household-invite-redemption-resend-and-rotation-single-use-and-retry-safe.md)

## Decision

Reserve one server-generated account UUID in Guardian before starting AuthNZ registration. Recover an interrupted registration only through that UUID and matching credentials. Commit the entire local acceptance in a single Guardian write transaction.

## Context

The per-user Guardian SQLite database owns household invites, relationships and plan materialization. AuthNZ owns accounts and may run on another backend. An AuthNZ commit can succeed even when its response or the subsequent Guardian transaction fails.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Match an existing account by name or email | Neither field establishes that this registration created the account. |
| Hold a Guardian writer through registration | This blocks unrelated writes during password hashing and still leaves a crash window between commits. |
| Create another account after a timeout | A lost response can conceal a successful commit. |

## Consequences

Guardian records a digest of the requested username and normalized email, the reserved UUID, a per-attempt identifier and a five-minute lease. Guardian stores no credentials. A caller can retry immediately after a reported interruption. A process crash can delay retry until the lease expires. A stale attempt cannot complete or release a newer reservation.

A definitive initial registration rejection releases the invite. After an uncertain outcome, retry with the same identity. If AuthNZ already committed, verify the active account and its credentials. Otherwise register with the same UUID. An expired token must be rotated before redemption. Rotation transfers an interrupted registration to the successor after the lease ends.

Guardian serializes provisioning, resend, rotation and acceptance with SQLite immediate transactions. A competing mutation returns a conflict, and a spent or expired token is no longer redeemable. The member, relationship, policies, activation history, audit entry, household and accepted invite become visible together. A local failure leaves the registration recoverable. A successful acceptance consumes the token even if the final HTTP response is lost.
