---
id: TASK-18265
title: Keep old claims when saving their replacements fails
status: Done
labels:
- claims
- database
- data-loss
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reprocessing a media item soft-deletes its claims and saves the new ones in separate transactions (persist_claims_if_applicable). A database failure between the two, or a failed save, leaves the item with no active claims, and a failed delete is only logged before the save carries on. Replace the claims in one transaction so any failure keeps the old claims active. Builds on PR 6035 and must merge after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failure between the delete and the save, or a save that stores nothing, leaves the old claims active on SQLite and PostgreSQL
- [x] #2 A failed delete stops the save and is reported like a failed save
- [x] #3 Reprocessing that finds no claims still clears the old claims
- [x] #4 Review assignment notifications are still recorded and dispatched, and only after the replacement is committed
- [x] #5 A failed save is still reported with stored_in_db 0, storage_error and a warning without failing the media item
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. This restores the intended behaviour of one save; it sets no new persistence rule. The delete and save share a transaction inside store_claims(replace=True), not around the call: store_claims also records and dispatches review notifications, and on PostgreSQL a caller-side transaction dispatched them before the commit and lost the new claims when a notification write failed (both reproduced with the new tests).
Review (Opus, two rounds): a failed replacement now raises, so a caller's own transaction rolls back too; the delete locks the Media row first, because on PostgreSQL two overlapping replacements left both claim sets active (reproduced) and delete-then-insert reversed the lock order of claim edits. Not fixed here: the extra claims_fts delete in soft_delete_claims_for_media that corrupts the SQLite index after repeated reprocessing, and claims_rebuild_service.py dispatching notifications before its commit. Both predate this change.
Verification at 32538144 (Python 3.12, private PostgreSQL 18 in UTC): new tests failed before the change on both databases (6 each; 3 more for the review fixes). After: 48 persistence and claims write tests, 451 other Claims tests, 10 review and settings API tests, 36 ingestion tests passed. Live server on SQLite and on PostgreSQL: a refused insert and, on PostgreSQL, a connection killed after the delete kept the old claims with a warning; the next save replaced them; reprocessing without claims cleared them. ruff and mypy ratchets, Bandit and shard coverage passed.
Carbon review + post-#6035 rebase: rebased TASK-18265 commits cleanly onto post-#6035 origin/dev (dropping criss-cross merge 1c19fdb81e7), cleared test_quality_triage tautology_suspect and mock_density in test_claims_utils_persistence.py, and added background task cleanup on early assertion failure.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
store_claims(replace=True) deletes a media item's old claims and saves the new ones in one transaction and records review notifications after the commit. persist_claims_if_applicable uses it, so a failed delete, save or commit leaves the old claims active and is still reported as a warning.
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
