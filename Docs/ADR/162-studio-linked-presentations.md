# ADR-162 — Linked Studio presentation media

**Status** Accepted

**Date** 2026-12-11

**Backfilled from** not backfilled

**Decision owner** Research Studio sync session

**Related task** TASK-12464.16.7 and Chatbook TASK-1602.16.7

**Related plan** [Studio file exchange](https://github.com/rmusser01/tldw_server/blob/dev/Docs/API/sync-v2.md#research-studio-files)

## Decision

Carry linked images and narration inside one self-contained JSON presentation in the existing Studio file selection. This extends Chatbook ADR-384 and tldw_server ADR-161. The saved revision remains a passive snapshot. Receipt does not publish a live Slides project or grant access to a specialist store.

## Context

Slide versions refer to user-owned output identifiers that cannot be resolved on another device. Some images are already inline. Preserve each link on its slide, including order, alternative text, dimensions and playback timing where present. Resolve only authorized saved media at the source. An unavailable, unsupported or inconsistent link holds the whole revision. Never follow an arbitrary URL or read a path supplied in a deck.

## Representation

Keep ordinary decks unchanged. For linked decks add a top-level `assets` map keyed by `sha256:<lowercase digest>`. Each value has exactly `mime` and `data_b64`. Slide `metadata.images` holds ordered image entries with `asset_ref` and optional alt, width and height. `metadata.studio.audio` holds an `asset_ref` and optional duration in milliseconds. The studio object can retain transition and timing settings. Resolve repeated references once. Require all assets to be referenced, verify their digests and media types, and include no external handles. Keep the existing 4 MiB budget for structured deck content and 128 MiB for the complete encoded file. Limit each image to 5 MiB, audio to 50 MiB and each slide to ten images. Use existing authenticated chunk transfer, owner checks, conflict handling, file history and atomic receipts.

## Alternatives considered

Separate uploads for the deck and each asset would need a new multi-record commit and recovery protocol. Keeping server links would break offline reads. A new archive format would require older peers to understand a new file descriptor before scanning ordinary Studio items.

## Consequences

The self-contained file can be copied and reopened offline. Base64 and headers count toward the overall limit. Older readers can hold unfamiliar deck content for an upgrade. Changed media creates a new complete snapshot.
