---
id: TASK-17011
title: Registration's PostgreSQL duplicate check compares username and email case-sensitively
status: To Do
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On PostgreSQL the registration duplicate check (registration_service.py:429-437) runs WHERE username = $1 OR email = $2 with the lowercased input, while the SQLite branch (:440-448) compares lower(username) and lower(email). An address an administrator stored in mixed case (Carol@example.com) therefore lets /register or a household invite create carol@example.com beside it on PostgreSQL: the case-duplicate pair TASK-16023 closes for email changes, reached through registration. Pre-existing; found by PR D's (TASK-16023) final review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On PostgreSQL, registration refuses a username or email that another account holds in another letter case, with /register's 409, proven by a PostgreSQL test
- [ ] #2 The SQLite and PostgreSQL duplicate checks compare the same way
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
