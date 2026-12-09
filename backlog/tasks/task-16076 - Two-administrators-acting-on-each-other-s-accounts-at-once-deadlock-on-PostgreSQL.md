---
id: TASK-16076
title: Two administrators acting on each other's accounts at once deadlock on PostgreSQL
status: To Do
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading for TASK-15682 (ADR 104, section "SQLite: one writer per request", the admin step-up token), not reproduced. On PostgreSQL the admin step-up token is recorded in the request's transaction (TokenBlacklist.use_once on the caller's connection); the row's foreign key keeps a FOR KEY SHARE lock on the acting administrator's users row until the request ends. The routes that act on a target account take FOR UPDATE on the target's users row: a role change, a password reset, an MFA requirement, a deactivation (read at services/admin_users_service.py:93 and core/AuthNZ/repos/users_repo.py:645; not an exhaustive list). Two administrators who act on each other's accounts at the same moment each hold a key-share lock on their own row and wait for FOR UPDATE on the other's, so PostgreSQL detects a deadlock and aborts one of the two requests. FOR NO KEY UPDATE does not conflict with FOR KEY SHARE and is enough where the target row's key does not change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A PostgreSQL test in which two administrators act on each other's accounts at the same moment shows the deadlock (one request aborted)
- [ ] #2 The target-row locks use FOR NO KEY UPDATE where the row's key does not change, and both requests in that test succeed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from its first id, which collided with a task created on dev at the same time.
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
