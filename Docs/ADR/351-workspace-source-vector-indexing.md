# ADR-351: Explicit workspace source vector indexing

**Status:** Proposed
**Date:** 2026-12-19
**Backfilled from:** not backfilled
**Decision owner:** Workspace requester
**Related task:** TASK-12020.45
**Related spec/plan:** [Workspace source vector indexing](../superpowers/specs/2026-12-19-workspace-source-vector-indexing-design.md)

## Decision

Run each explicitly requested owned source reindex as a durable media ingest Job using the existing ingest worker and Media generation publication, without requiring Redis.

## Context

A published clone is independent of its original. It can be text-searchable without vectors. Creating or opening it is not consent to send text to an embedding provider. The current workspace source ingest handler inspects readiness but does not generate vectors. Local installations need a path on the same Jobs infrastructure as ingestion.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Dispatch the media embedding API for each source | ADR-022 uses Redis Streams for delivery, not present on all self-hosted installations. |
| Embed inside the clone or an API background task | Couples a successful copy to optional provider work or loses progress on restart. |
| Start a dedicated embedding service | Adds an operator dependency when the media ingest worker already supports provider calls. |

## Consequences

ADR-003 governs user-visible work. This is a separate ingest command, not a replacement for the ADR-022 media embedding API or activation of the dormant ADR-060 workflow. The worker must revalidate owner, source revision, consented provider configuration and lease. It must use the existing generation-ordered publication boundary (see proposed ADR-123) and verify persisted vectors before claiming readiness. The clone result remains an immutable receipt. This path requires a media ingest worker and a supported persistent vector store but not a second queue service.

## Follow-up

Verify replay, retry, ownership, provider limits, worker deployment and vector-only recipient retrieval before enabling the action.
