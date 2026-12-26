# ADR-337: Video transcript reuse across owners

**Status:** Proposed
**Date:** 2026-12-15
**Backfilled from:** not backfilled
**Decision owner:** Media ingestion maintainers, pending review
**Related task:** TASK-15721.2733
**Related spec/plan:** [PostgreSQL media source owner identity](093-postgresql-media-source-owner-identity.md)

## Decision

Keep editable media and transcript references owner-scoped and allow cross-owner reuse only of immutable machine segments from independently verified public downloads with matching transcription settings.

## Context

An owner can change a video's transcript, title, author and other metadata after ingestion. Identical URLs and file hashes establish no right to those changes. Even the same URL can return different media depending on access, source edits or authentication.

The existing registry now keys each pointer by owner as well as source and settings. Reads verify the owner, use the caller's resolved database and check shared-table row ownership. Legacy global pointers are ignored. Cookie and custom input contexts bypass pointer reuse.

A worker may reuse a separate in-memory snapshot only after a new policy check, anonymous download to empty staging, file validation and quota check. The YouTube extractor must report public availability and the exact requested video ID on the download. The key binds that ID to the downloaded bytes, resolved local provider, model, language, clip and voice activity detection settings. Custom vocabulary, hotwords, diarization, disabled transcript caching and requests for intermediate audio are excluded. Only machine text and timing fields enter the cache, before downstream edits, analysis or persistence.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Read a previous owner's normalized artifact | An editable owner record cannot attest to the original machine output or current public access. |
| Eliminate all cross-owner reuse | This would repeat local speech inference even when both callers independently retrieved the same public media under identical settings. |
| Persist public artifacts in a shared database | This would require a new retention and invalidation policy for material that can become private. |

## Consequences

Each caller still downloads and validates the media and runs their own analysis. The worker keeps up to 64 snapshots of at most 128 KiB each for 15 minutes. Cache misses, restarts, ineligible requests and evictions fall back to ordinary transcription. No schema migration or global pointer backfill is required.
