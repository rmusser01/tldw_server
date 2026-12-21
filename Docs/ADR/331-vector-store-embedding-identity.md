# ADR-331 · Persist the embedding identity of each vector store

**Status:** Proposed
**Date:** 2026-12-14
**Backfilled from:** Not backfilled
**Decision owner:** Pending maintainer review
**Related task:** TASK-15721.2683
**Related plan:** Implementation notes on TASK-15721.2683

## Decision

Store the first resolved provider and model in the owner's vector store registry. Use that pair for automatic text embedding throughout the store's lifetime and enforce the current provider and model policy before each embedding operation.

## Context

Two models can produce vectors of the same length whose coordinates have different meanings. Changing a deployment default or the order of an allowlist could silently mix such vectors. [ADR-022](022-embeddings-api-and-media-pipeline.md) describes the embeddings pipeline. The vector store API also needs to preserve the original choice between requests, including on adapters that cannot round-trip collection metadata.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Derive the model from dimensions or current policy | Neither uniquely identifies the original embedding space. |
| Rely solely on adapter metadata | A backend can omit the model even after creation. |
| Re-embed every legacy collection | That can incur provider charges and some collections have no source text. |

## Consequences

A unique key in the existing per-owner SQLite registry serializes the first choice. The registry must accompany the vector data across restores and replicas. Removing the catalog entry removes the choice. A duplicate inherits a known pair. Operator policy can prevent further text operations without silently switching models.

Legacy model-only metadata uses the configured provider once. Operators must check that provider before first use. With no recorded model, only a confirmed empty store can adopt a default. A populated store with unknown provenance requires explicit vectors or a rebuild. The caller remains responsible for the provenance of supplied vectors and copied media embeddings.
