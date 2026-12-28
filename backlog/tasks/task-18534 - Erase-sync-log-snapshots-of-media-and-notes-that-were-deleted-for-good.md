---
id: TASK-18534
title: Erase sync log snapshots of media and notes that were deleted for good
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Account erasure removes the sync_log snapshots of media and notes that still exist. By reading the code, media deleted for good earlier (and notes deleted through delete_note with hard_delete) may leave their snapshots, as chats did until TASK-18530. Not reproduced yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test shows whether erasure leaves snapshots of media and notes deleted for good earlier
- [ ] #2 Erasure removes them on SQLite and PostgreSQL without touching another owner's rows
- [ ] #3 The same is checked for study tables: study_packs and flashcard_citations copy messages chosen as sources, and their triggers write that text to sync_log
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
