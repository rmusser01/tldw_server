# ADR-167: Settle verified hydration metadata in local Chroma

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** Not backfilled
**Decision owner:** Native chat erasure workstream
**Related task:** TASK-13261.4.3.13
**Related plan:** [Native fork destructive erasure and recovery](../../IMPLEMENTATION_PLAN_native_fork_destructive_erasure_recovery.md)

## Decision

The private configured-owner verification phase can rewrite exact OpenWebUI chat identifiers in the metadata and replay records of a qualified local Chroma catalog while holding the native storage session and closed owner gate.

## Context

Hydration receipts can identify chat provenance on an independently retained library item. The original file, its document text, and its published embeddings belong to the retained library item. Chroma stores metadata in live SQLite rows and in its replay queue. An SDK metadata update records a new operation while leaving older reachable queue entries. A buffered collection still needs existing queue vectors and sequence positions.

## Alternatives considered

| Option | Consequence |
| --- | --- |
| SDK metadata update | Adds a new revision and can leave the original identifier in an earlier replay entry. |
| Purge or rebuild the collection | Risks losing required buffered records or changing unrelated vectors, checkpoints, and publication identities. |
| Bounded SQLite metadata transaction | Preserves the validated native layout and rewrites both reachable representations under one writer. |

## Consequences

- Reuse the [native Chroma session](095-coordinated-chroma-sdk-storage-lifetimes.md), [media publication evidence](123-media-embedding-publication.md), and [native erasure ownership](152-native-chat-asset-byte-and-quota-lifecycle.md). Prepare an exact post-cleanup projection digest in the closed hydration receipt when a bound projection changes. This supports retry after the Chroma commit and before the owner transition.
- Qualify the same single-user SQLite and local APFS profile, supported Rust catalog and index layout, and settled publication journal. Keep the native session exclusive through validation, SDK shutdown, cleanup, and final verification. Check the opened SQLite writer's file identity, main path, and exact schema before updates.
- Restrict writes to proved provenance in live scalar and array metadata, recognized extra metadata, and the replay queue. Match normalized identifiers against their exact typed values. Ambiguous rows, unknown profiles, and pending recovery keep verification pending.
- Preserve row revisions, replay events, vector payloads, documents, unrelated fields, and indexes. Use the native null marker when a replay operation must remove a property.
- Verify the committed catalog and recheck it before marking the closed epoch verified. Reopening checks again under the same lock order. A late copy still blocks reopening. The SQLite transaction covers the current qualified store and its replay queue. This decision makes no claim about filesystem snapshots or earlier backups.
