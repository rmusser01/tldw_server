---
id: TASK-18002
title: Check whether Buddy turns still run after their request ends on PostgreSQL
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
From the review of TASK-17997; not reproduced. core/Buddy/turns.py starts tasks inside the request, so they inherit its database operation, which closes when the answer is sent. On PostgreSQL the queued turn could then fail and stay queued.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A queued Buddy turn finishes on PostgreSQL, with a test, or the report is closed as not reproducible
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
