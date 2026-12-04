# ADR-132 Claim edit vector reconciliation

**Status:** Proposed
**Date:** 2026-12-03
**Backfilled from:** not backfilled
**Decision owner:** Claims and Media DB maintainers
**Related task:** TASK-15721.2433

## Decision

Commit pending vector identifiers in the Media database transaction that edits the source claim. Scope the work by media owner and claim UUID. If historical media lacks a canonical owner, preserve the edit with unassigned work. Resolve that work only when the same claim and media identify a canonical owner. A request can attempt immediate delivery. A lifecycle worker revisits durable rows in existing workspaces after restart and on subsequent sweeps.

## Context

Claim edits update SQL and a Chroma collection. The historical ingestion ID and the edit ID use different text digests. Several live claims can share either ID. A provider call can fail after SQL commit, and a second edit can finish while the first provider call is still running.

## Alternatives considered

Rebuilding the media can replace human corrections. An in-memory queue loses work at restart. Requiring Claims Jobs would leave the default local deployment without delivery. The dormant Embeddings workflow in ADR-060 applies to its dedicated Jobs foundation. This projection follows the existing owner-scoped Claims data directly.

## Consequences

Pending rows store scoped vector IDs and revisions without claim text. Compute the embedding outside SQL write locks. Take Chroma storage access before the Media write fence, verify the latest claim, upsert its canonical vector, then delete only explicitly recorded IDs unreferenced by live siblings or other pending edits. Commit acknowledgment last. Failures may repeat provider work and idempotent Chroma operations. Short cross-store publication sections temporarily serialize edits for that media. Keep periodic recovery independent of user-facing Jobs and exclude ephemeral vector storage from acknowledgment. SQLite upgrades its additive outbox on ordinary writable initialization. Recovery discovers destination owners from durable work inside each existing file. When the owner’s own SQLite workspace contains a competing local media ID, retain work from the foreign workspace until the collision is resolved. PostgreSQL operators deploy the outbox, index and row-level policy through Media schema-owner reconciliation before starting restricted runtime workers.

Related decisions include [ADR-022](022-embeddings-api-and-media-pipeline.md) and [ADR-060](060-embeddings-durable-workflow-foundation.md).
