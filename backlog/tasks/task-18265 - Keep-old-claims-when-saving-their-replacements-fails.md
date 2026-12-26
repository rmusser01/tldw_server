---
id: TASK-18265
title: Keep old claims when saving their replacements fails
status: To Do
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
- [ ] #1 A failure between the delete and the save, or a save that stores nothing, leaves the old claims active on SQLite and PostgreSQL
- [ ] #2 A failed delete stops the save and is reported like a failed save
- [ ] #3 Reprocessing that finds no claims still clears the old claims
- [ ] #4 Review assignment notifications are still recorded and dispatched, and only after the replacement is committed
- [ ] #5 A failed save is still reported with stored_in_db 0, storage_error and a warning without failing the media item
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
