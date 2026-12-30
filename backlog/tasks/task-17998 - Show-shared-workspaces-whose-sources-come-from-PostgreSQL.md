---
id: TASK-17998
title: Show shared workspaces whose sources come from PostgreSQL
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035; the same on dev. On PostgreSQL the date a source was added has no time zone, and the shared workspace answer requires one, so every shared workspace with a source answered 503 to the people it was shared with.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A shared workspace with sources opens on PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The stored date is read as UTC, which is what is written. The test failed before the fix, 654 sharing tests pass, and a member opened the shared workspace on the live server. The owner's own view misreads the same date by the UTC offset: TASK-18000.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
People can open workspaces shared with them on PostgreSQL.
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
