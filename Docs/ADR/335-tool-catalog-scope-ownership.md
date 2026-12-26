# ADR-335: Preserve tool catalog ownership when deleting an organization or team

**Status:** Proposed

**Date:** 2026-12-15

**Backfilled from:** not backfilled

**Decision owner:** AuthNZ and MCP maintainers

**Related task:** TASK-15721.1341

**Related spec/plan:** [AuthNZ database configuration](../AuthNZ/AUTHNZ_DATABASE_CONFIG.md#tool-catalog-scope-upgrade)

## Decision

Require explicit removal of every dependent MCP tool catalog before deleting an organization or team, including catalogs attached to a child team of a deleted organization.

## Context

Tool catalogs use the pair of organization and team IDs to define scope. A null pair denotes a global catalog. Clearing a foreign key during owner deletion therefore moves a catalog into another scope. Its grants could become visible to a broader audience or collide with an existing name. Names must be unique under the database's lowercase comparison for each exact pair, including nulls. Disabled catalogs retain both their names and their owners.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Set the deleted owner ID to null | Changes visibility and can conflict with a catalog in the destination scope. |
| Cascade catalog deletion | Removes grants and entries without an explicit catalog management action. |
| Rename or merge catalogs automatically | Alters existing name references or combines independently managed grants. |

## Consequences

A blocked deletion returns HTTP 409. The membership writer rolls back the scope change and its associated work in the existing [ADR-085](085-authnz-membership-writer-transaction-and-version-ownership.md) transaction. Catalog administrators must review and remove dependent catalogs before retrying. PostgreSQL enforces restrictive foreign keys. SQLite guards owner deletion before its legacy foreign keys can clear the scope, preserving existing catalog IDs and entries without a table rebuild.

Upgrades stop on duplicate names within a scope. Operators must choose how to disambiguate the names before installation can finish. The [upgrade guide](../AuthNZ/AUTHNZ_DATABASE_CONFIG.md#tool-catalog-scope-upgrade) describes how to identify affected records without modifying them.
