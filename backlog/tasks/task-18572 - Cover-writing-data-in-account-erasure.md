---
id: TASK-18572
title: Cover writing data in account erasure
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
No account erasure category covers the writing_* tables (sessions, templates, themes and word clouds, which hold words of the user's text) and the manuscript_* tables of the chat database. Found by the review of TASK-18530, by reading the code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Writing sessions, templates and manuscripts are erased with the account, or have a documented reason to stay
- [ ] #2 A test on SQLite and PostgreSQL shows this, with another account's data untouched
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
