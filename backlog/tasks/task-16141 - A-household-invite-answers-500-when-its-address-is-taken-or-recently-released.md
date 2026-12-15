---
id: TASK-16141
title: A household invite answers 500 when its address is taken or recently released
status: To Do
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The household invite accept path (family_wizard.py, the register_user call near :357) has no handler for DuplicateUserError, so an invite whose address is already in use, or was released by another account in the last 7 days (TASK-15685 #2), answers 500 instead of a 409. Predates TASK-15685; found by its part b whole-branch review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A household invite whose address is in use or recently released answers 409 with the same detail as /register, proven by a SQLite and a PostgreSQL test
- [ ] #2 No other invite outcome changes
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
