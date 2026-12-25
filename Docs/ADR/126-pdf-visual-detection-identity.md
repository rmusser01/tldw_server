# ADR-126 PDF visual detection identity

**Status:** Proposed

**Date:** 2026-12-02

**Decision owner:** Media ingestion maintainers, pending review

**Backfilled from:** Not backfilled

**Related task:** TASK-15721.2086

**Related design:** [Visual RAG ingestion](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Product/Vision-RAG-add-PRD.md)

## Decision

Store PDF detections in the owner's existing `VisualDocuments` table. A complete scan can replace only rows it can identify as generated for the same saved Media UUID.

## Context

People can create visual records on the same media item. They can choose the same label, caption, page and coordinates as the PDF detector. Jobs can retry after another worker has processed the same file, and an optional detector can return a partial result.

## Identity and replacement

The generated UUID uses UUIDv5 with the URL namespace and the name `tldw:visual:pdf:{media_uuid}:{metadata}`. The metadata string is the stored JSON for the source tag `pdf_vlm`, page, label, score and bounding box. When these fields repeat within the same scan, the second and later occurrences include their ordinal. The writer serializes it with Python's sorted-key JSON encoding and rejects non-finite numbers. The reconciler verifies this UUID against the stored metadata before retiring or restoring a row. Manual inserts continue to allocate independent UUIDs. Existing unmarked records retain their identities.

The writer serializes replacement for a media item, preserves existing manual records, and fills the remaining configured capacity in detection order. This preserves multiple tables even when the detector reports the same unknown bounding box for each. A changed detection gets its own UUID. Missing generated rows are soft-deleted using the existing version and sync-log conventions. A detection that returns after removal reactivates its original UUID.

A completed empty scan can retire all generated rows. Partial or unavailable results retain the last complete set. A failed visual write rolls back the scanned PDF write and the replacement together.

## Alternatives considered

Replacing every visual record on overwrite would erase hand-authored data. Matching captions or coordinates could classify a manual record as generated. A separate provenance table could represent ownership explicitly, but it would need a migration on both supported database backends.

## Consequences

Changes to the canonical metadata encoding or UUID input must continue recognizing existing generated rows, or migrate them. The configured cap applies to active records. Existing manual records can already exceed that cap and are preserved.
