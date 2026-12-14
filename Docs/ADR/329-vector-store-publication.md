# ADR-329 · Publish vector stores through their owner registry

**Status:** Proposed
**Date:** 2026-12-14
**Backfilled from:** not backfilled
**Decision owner:** Pending maintainer review
**Related task:** TASK-15721.2684, .2685, .2686, .2687 and .2692
**Related spec/plan:** [Vector store operations](../API-related/Vector_Stores_Admin_and_Query.md)

## Decision

Use the existing per-user SQLite registry as the publication boundary for newly allocated OpenAI-compatible vector stores. Hold a unique normalized name claim while the provider creates or fills the collection. Commit the public name and metadata together only after successful writes. A rename retains the old registration until that commit.

## Context

A provider can expose a collection before the last copy page or embedding slice succeeds. Checking an available name before provisioning also allows two workers to create collections for the same owner and name. The providers do not share metadata mutation semantics or a transaction with SQLite. ADR-022 governs embedding requests and ADR-060 covers a separate Jobs workflow.

## Alternatives considered

| Option | Reason for passing it over |
| --- | --- |
| Delete incomplete destinations on error without a publication gate | A reader can observe an unfinished copy and deletion can fail. |
| Hold a SQLite writer transaction throughout provider work | Unrelated names would wait for embedding generation and network I/O. |
| Rely on provider collection metadata for names | pgvector uses tables and needs a durable owner projection across adapter restarts. |

## Consequences

- New opaque IDs use `vs_p` followed by 24 hexadecimal characters. Their registry entry is required for visibility, including during provider fallback. Legacy IDs remain readable. The first mutation discovers legacy provider names once per owner.
- Workers for an owner must share the same registry. Back up and restore it alongside the provider data. Deploy the new code to all writers together. Older workers do not observe pending claims.
- Failed and cancelled creations release their names and attempt deletion by the exact allocated ID. If deletion fails, the hidden collection may require operator cleanup. A hard process stop can leave a claim requiring reconciliation. Never reclaim it while its writer could still be running.
- Existing-store refreshes keep acknowledged writes. Batch status records the retained count. Status updates and provider publication span separate stores. A process stop or sustained database outage can require reconciliation.
