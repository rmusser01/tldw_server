# ADR-339: Administrative password change challenge

**Status:** Proposed
**Date:** 2026-12-16
**Backfilled from:** not backfilled
**Decision owner:** AuthNZ maintainers
**Related task:** TASK-15721.1577 and TASK-15721.1579
**Related spec/plan:** [Authentication contract](../../tldw_Server_API/app/core/AuthNZ/README.md#administrative-password-resets)

## Decision

When an administrator requires password replacement, complete the configured login factors and return a reset-only challenge before issuing any user session.

## Context

The admin operation records a durable requirement. Clients need a way to satisfy it even when outbound mail is unavailable. Password recovery already stores single-use token hashes, applies strength checks and revokes sessions in the same transaction.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Restrict an ordinary session to a route list | Every consumer would need to understand the restriction. |
| Require an email link for every administrative reset | A temporary password would be unusable on installations without outbound mail. |

## Consequences

Clients must distinguish a password change challenge from an MFA challenge on HTTP 202. The response carries no session credentials. Each challenge belongs to one reset and becomes unusable once the requirement clears. Competing session inserts recheck the account row. Both optional and mandatory administrative resets revoke the target's sessions within the password write transaction.

## Follow-up

Review the proposed response contract with clients before promoting it to an accepted decision.
