# ADR-298: Bind data subject request retries to authorized intake

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** Not backfilled
**Decision owner:** Admin and AuthNZ maintainers
**Related tasks:** TASK-15721.1518 and TASK-15721.1521
**Related decision:** [Scoped organization and team authorization](017-scoped-org-team-rbac-core-semantics.md)

## Decision

Keep the global unique client request ID. Return the recorded request only when the current authorized caller, scope, resolved subject, operation, category set and notes match. Return HTTP 409 with a generic conflict code for a mismatch or unverifiable scope.

## Context

The preview authorizes the incoming subject and counts current data. A client ID collision previously returned an earlier record regardless of that authorization. Counts can legitimately change on a retry, and identifiers such as email and user ID can resolve to the same person.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Allocate separate IDs per caller | Changing the unique index would require migrating historical rows whose original scope is unknown. |
| Compare entire previews | Changes in counts or category order would prevent valid retries. |

## Consequences

The existing transaction and uniqueness constraint select the winning row. The repository keeps a versioned digest of the authenticated principal, credential and scope in coverage metadata and omits the digest from returned records. A newly scoped request cannot establish the original scope of a historical row without that digest, so it receives a conflict. The previous record stays available through authorized history. Callers should review history before issuing a new ID. Replays return the original preview and current review status.
