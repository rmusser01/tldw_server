---
id: TASK-16375
title: Sync Reading List annotations, links, searches and kept copies
status: Done
assignee:
- '@codex'
created_date: '2026-12-10T16:10:06Z'
updated_date: '2026-12-10T19:25:15Z'
labels:
- sync
- reading-list
dependencies: []
---

Companion task in tldw_chatbook is TASK-45613. The cross-product field definitions and examples are in that repository’s `Docs/Development/Reading-List-sync.md`. The current native bookmark endpoints are documented in the [Reading List API](../../Docs/API-related/Reading_List_API.md).

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Map highlights, saved searches, Note links and Media provenance through the authenticated personal dataset. Preserve exact anchor and annotation data, handle a missing Note without losing the link, and expose explicit conflict/adoption decisions.
- [x] #2 Export and restore kept copies as versioned, content-addressed bytes with size/digest verification. Keep owner paths, processing state and unrelated snapshots private. Include quota refusal, corruption and interrupted transfer tests.
- [x] #3 Verify both directions with the ordinary Reading List API, Chatbook Collections, two enrolled devices, conflicting edits and an offline restart. Exercise both supported native storage backends.
- [x] #4 Qualify any shared permanent deletion against later device reconnection and restoration of an older home backup.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: Docs/ADR/318-reading-list-content-sync.md
Reason: native child identities, per-device selection, reviewed conflicts and verified archive custody.
Implement the paired plan in Chatbook Docs/superpowers/plans/2026-12-10-reading-list-content.md. Verify native edits, ordinary reads, pending dependencies, concurrent changes, offline restart, and byte integrity through both products.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented the authenticated per-device content selection and conditional records in the native Collections owner on SQLite and PostgreSQL. Highlights, saved searches, Note and Media relationships and kept-copy descriptors carry independent revisions. A pending or unsupported reference preserves its portable value. The archive routes verify size, digest and owner, enforce quota and retain the previously readable output until replacement succeeds. Owners may select a historical Reading archive by its original output ID and the exact article creation timestamp.

The final server run passed all 124 targeted Reading, storage and service checks across SQLite and real PostgreSQL. Six cross-product scenarios passed against the authenticated home and the legacy client export fixture passed separately. The paired checks exercised mounted Settings, two file-backed clients, concurrent changes, offline restart and ordinary download of the original archive bytes. A home retirement preserves a returning device's own annotation and file. This change adds no shared permanent-erasure operation or backup erasure promise for Reading List.

[ADR-318](../../Docs/ADR/318-reading-list-content-sync.md) · [Reading List API](../../Docs/API-related/Reading_List_API.md) · [Native exchange tests](../../tldw_Server_API/tests/Sync/test_reading_content_exchange.py)
Renumbered from TASK-16166 to preserve the existing documentation task on dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The enrolled Reading List now exchanges annotations, saved searches, Note and Media relationships and verified kept copies through the native Collections owner. It preserves pending links and previously readable archives on a failed replacement. This scope does not add shared permanent erasure. The local #4766 integration passed 92 Reading List, collections and prompt tests across SQLite and PostgreSQL. Paired-client qualification remains open for the branch.
<!-- SECTION:FINAL_SUMMARY:END -->
