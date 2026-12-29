---
id: TASK-17010
title: A household invite registers without /register's username rules, busy answer
  and rate limit
status: To Do
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
POST /wizard/invites/accept/register (family_wizard.py:400-404) differs from /register (auth.py:3969) in three ways. (1) It passes body.username as typed (family_wizard.py:413 and :415), so the reserved names /register refuses (auth_schemas.py:56-62: admin, root, system, api) are accepted, and on PostgreSQL 'Carol' and 'carol' can both register (registration_service.py:431-437 compares username = $1 with the lowercased input). (2) A busy AuthNZ database (ConnectionPoolExhaustedError, DatabaseConcurrencyConflict, DatabaseLockError, TimeoutError) answers 500, where /register answers 503 (auth.py:4156-4166). (3) The route has no check_auth_rate_limit dependency, which /register has. Found by PR D's (TASK-16141) final review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A household invite lowercases the username and refuses the reserved names as /register does, proven by a SQLite and a PostgreSQL test
- [ ] #2 A busy AuthNZ database answers 503 on accept/register as on /register, and a test pins it
- [ ] #3 accept/register is rate limited by check_auth_rate_limit, and a test pins it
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
