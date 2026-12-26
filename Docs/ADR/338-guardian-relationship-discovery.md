# ADR-338: Guardian relationship discovery across per-user stores

**Status:** Proposed
**Date:** 2026-12-15
**Backfilled from:** not backfilled
**Decision owner:** TASK-15721.2921 reviewers
**Related task:** TASK-15721.2921
**Related spec/plan:** [Guardian and self-monitoring](../Design/Guardian_Self_Monitoring.md)

## Decision

Keep the guardian's per-user SQLite record authoritative and use a rebuildable index under `USER_DB_BASE_DIR` to route dependent requests by authenticated user ID and relationship ID.

## Context

[ADR-020](020-db-management-per-user-paths-and-content-backend.md) assigns per-user path resolution to DB Management. The dependent's database lacks the relationship, queued wizard plans and audit trail created by the guardian. The former acceptance flow looked for consent in the dependent's file before opening the guardian's file, so a pending link could remain unreachable.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Copy relationship state to both users | Revocation and consent can diverge between files. |
| Search personal databases during startup or requests | Discovery would read unrelated accounts and grow with the entire deployment. |
| Encode an owner ID in new relationship IDs | Listing would still require discovery, and historical IDs lack that information. |

## Consequences

The index contains only the dependent, relationship and guardian IDs. Treat it as private account metadata. It supplies candidates. The service checks both participants on the actual relationship and reads current state from that store before acting. Dissolved links remain available as history. The self-monitoring partner workflow remains separate.

Creation writes the pointer through the same SQLite connection and transaction as the relationship. SQLite WAL does not guarantee cross-file atomicity on host failure. Missing pointers can be rebuilt from named owners, and missing or mismatched owner rows do not authorize access. Historical guardian-only links become discoverable after an operator indexes those owners or the guardian lists relationships. See the [upgrade instructions](../Design/Guardian_Self_Monitoring.md#relationship-discovery-and-upgrades).
