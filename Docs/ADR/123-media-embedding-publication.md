# ADR-123: Publish complete generated media embeddings

**Status:** Proposed
**Date:** 2026-12-02
**Related task:** TASK-15721.2010

## Decision

Publish all generated chunks for one owner and media item under the canonical Chroma storage session. Record the previous rows in an owner-local SQLite undo journal before changing Chroma. Commit the successful generation and discard the undo rows in one SQLite transaction after the Chroma writes have succeeded.

## Context

The status endpoint, RAG searches and existing clients read a shared collection directly. They depend on existing media metadata and chunk IDs. Chroma exposes separate upsert and deletion operations. A worker can stop after updating the common prefix and before deleting an obsolete suffix. A slow provider can also finish after a later request has already published.

## Alternatives considered

- Deleting the old rows before storing their replacements loses the last successful result on failure. Upserting first leaves old chunks searchable when a replacement is shorter.
- A collection per generation plus an active pointer requires every reader and cross-media search to resolve pointers, including existing persisted collections.
- The dormant Jobs workflow foundation in ADR-060 has separate execution and recovery contracts. Activating it would also require migrating inline ingestion and reprocessing.

## Consequences

- New Jobs admissions carry an owner-local sequence in their stored payload. An inline call reserves its sequence before generating any embeddings. The latest **successful** generation fences delayed publications, including empty results. Superseded storage attempts return the published count and leave Media readiness untouched. Pre-upgrade stages pin their original Jobs root order, or the retained source-artifact timestamp when the root is unavailable. An immutable per-root marker preserves that order on redelivery, below modern admissions.
- [ADR-022](022-embeddings-api-and-media-pipeline.md) governs Jobs and Redis stage ownership. The write uses the existing [Chroma storage session](095-coordinated-chroma-sdk-storage-lifetimes.md). It leaves paid provider work outside the store lock.
- The temporary journal contains the old vectors, metadata and documents of the media item being replaced. It lives beside the owner's Chroma directory, uses private file permissions, and reclaims the temporary pages when the operation settles. Backup and restore the owner's index and its journal together while writes are quiescent.
- The asynchronous Media endpoint runs native publication on a worker thread. Cancelling a queued request prevents the write. Once publication starts, cancellation waits for the writer and cache invalidation to finish so concurrent HTTP reads can still make progress.
- An interrupted write is undone on the next ordinary SDK open. A strictly read-only open reports pending recovery until a writer-capable open performs it. An unavailable rollback remains pending. Explicit in-memory indices keep their publication state in memory.
- All writing processes for one store must use this contract before relying on replacement ordering. Earlier binaries neither check the generation nor recover an interrupted replacement.

Collections jobs without a Media identity retain their historical chunk IDs, search collection and upsert behavior. Their content-item keys do not authorize deletion of any media chunks. Historical overlapping item and media IDs remain ambiguous for consumers of that shared key.
