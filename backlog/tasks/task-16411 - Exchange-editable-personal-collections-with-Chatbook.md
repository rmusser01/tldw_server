---
id: TASK-16411
title: Exchange editable personal collections with Chatbook
status: Done
labels:
- sync
- collections
references:
- Docs/ADR/158-editable-personal-collections.md
- Docs/API-related/Personal_Collections_API.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give each user editable mixed personal collections in the native product and independently enrolled two-way exchange with Chatbook.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The authenticated product API and web client create, edit, reorder, archive and restore collections with ordered mixed and unresolved references.
- [x] #2 SQLite and PostgreSQL enforce personal ownership, conditional native writes and durable replay under distinct per-device selection.
- [x] #3 Two file-backed Chatbook clients and the real home verify both directions, offline restart, first link and conflict review.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes
ADR path: Docs/ADR/158-editable-personal-collections.md
Reason: distinct product, personal ownership, revisioned aggregate and reversible editing.
Implement and verify native API, web editor, durable device receipts and both storage backends using the paired Chatbook plan under Docs/superpowers/plans/2026-12-10-personal-collections.md.
Implemented the authenticated product and exchange under Docs/ADR/158-editable-personal-collections.md. The native web editor, idempotent create, version evidence, conditional writes and per-device selections share an account-scoped Collections database on SQLite and PostgreSQL. The Chatbook paired suite verified both directions and backup rollback in addition to native backend, cache, schema and browser checks. Bandit reported no new medium or high findings. A separate existing PostgreSQL file-export test also fails on the unchanged base because its fixture omits AuthNZ user 2 (test_export_job_failure_cleans_its_temp_file_under_rls). The final server suite passed 108 targeted checks and the paired client suite passed five authenticated scenarios. A live browser also retried a committed create using the same draft UUID and Chatbook verified ancestry before applying the browser edit.
Renumbered for #4766 because #4478 already uses TASK-16168.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The native product and Chatbook now exchange editable collections and ordered mixed membership in both directions. Device consent and version evidence protect concurrent edits, retries and restored databases.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
