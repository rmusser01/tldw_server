---
id: TASK-18535
title: Overwrite erased text in unused SQLite pages after account erasure
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After an account erasure no table holds the text, but its bytes stay in unused pages of the SQLite file and in the write-ahead log until SQLite reuses them. A live run on 2026-12-28 found erased chat words in both; VACUUM removed them from the file. This applies to every category. PersonalizationDB and Sync_DB already use PRAGMA secure_delete.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After erasure the database file and its write-ahead log hold none of the erased text, for each category
- [ ] #2 The cost on a large library is measured, and an interrupted cleanup can be repeated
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
