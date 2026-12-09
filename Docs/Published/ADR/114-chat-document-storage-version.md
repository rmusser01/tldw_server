# ADR-114: Chatbook document storage has a named ChaCha schema version

**Status:** Proposed
**Date:** 2026-11-30
**Backfilled from:** not backfilled
**Decision owner:** Repository owner review requested
**Related tasks:** TASK-15721.3494 and TASK-15721.3498

## Decision

ChaCha database initialization installs Chatbook document storage under the `chat_document_generator` entry in its existing `db_schema_version` registry. The first version owns generated documents, generation jobs, active prompt history and legacy prompt configurations.

## Context

These tables historically appeared when the document service first opened a SQLite user file. The global ChaCha version alone cannot tell whether that happened. PostgreSQL shares its ChaCha schema across users. An untargeted adoption of rows from a pre-existing PostgreSQL relation would have no reliable source for tenant identity.

## Alternatives considered

| Option | Consequence |
| --- | --- |
| Allocate the next global ChaCha migration | The pending Research Study migration already uses that version on both backends. A database opened by either release needs an independent way to identify its document schema. |
| Keep initialization in the document service | A warm GET would continue to require schema authority and could start a write transaction. |

## Consequences

The SQLite writer transaction and the established PostgreSQL ChaCha schema lock serialize concurrent installations. Each installer rechecks the named version after acquiring its lock and commits schema, data repair and version together. A newer component version stops initialization. Runtime document operations use ordinary data permissions.

SQLite keeps each user's existing file, prompt history and document IDs. PostgreSQL allocates identities natively and forces row-level policies on all four tables. Tenant identities come from the existing authenticated ChaCha checkout. A conflicting unversioned PostgreSQL table aborts installation and leaves the existing objects intact for owner review.

The source database continues to follow the per-user backend rules and entry-point checkout lifetime. [ADR-020](020-db-management-per-user-paths-and-content-backend.md) and [ADR-080](080-chacha-postgres-checkouts-owned-by-entry-points.md)
