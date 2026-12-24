---
id: TASK-16076
title: Two administrators acting on each other's accounts at once deadlock on PostgreSQL
status: Done
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading for TASK-15682 (ADR 104, section "SQLite: one writer per request", the admin step-up token), not reproduced. On PostgreSQL the admin step-up token is recorded in the request's transaction (TokenBlacklist.use_once on the caller's connection); the row's foreign key keeps a FOR KEY SHARE lock on the acting administrator's users row until the request ends. The routes that act on a target account take FOR UPDATE on the target's users row: a role change, a password reset, an MFA requirement, a deactivation (read at services/admin_users_service.py:93 and core/AuthNZ/repos/users_repo.py:645; not an exhaustive list). Two administrators who act on each other's accounts at the same moment each hold a key-share lock on their own row and wait for FOR UPDATE on the other's, so PostgreSQL detects a deadlock and aborts one of the two requests. FOR NO KEY UPDATE does not conflict with FOR KEY SHARE and is enough where the target row's key does not change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A PostgreSQL test holds two administrators' requests, each acting on the other's account with a step-up token, until both have recorded their step-up and wait on the other's users row, then releases them: both answer 200 and both actions are stored, for a role change, a password reset, an MFA requirement and a deactivation. On the parent commit PostgreSQL aborted one request as a deadlock (500).
- [x] #2 The target-row locks of PUT /admin/users/{id}, its reset-password and mfa/require, and DELETE /admin/users/{id} use FOR NO KEY UPDATE (admin_users_service.py and the profile-version gateway's CTE). A write that changes a key column (email or username) still takes FOR UPDATE and is documented in ADR 104.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from its first id, which collided with a task created on dev at the same time.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The target user row is locked FOR NO KEY UPDATE, so the foreign key's KEY SHARE lock held by the other administrator's step-up no longer blocks it. Commits 4f50f2a031 (the lock), a06e8bcba8 (pin the role write, correct the verify-transaction reason) and e93b8f25c3 (test fake matches FOR NO KEY UPDATE). Tests: AuthNZ/integration/test_admin_step_up_token_postgres.py::test_admins_acting_on_each_other_at_once_both_succeed_pg (four cases), Admin/test_admin_users_role_consistency.py, UserProfile/test_profile_version_gateway.py. The residual (a key-column write) is in ADR 104 Known limits. DoD #4: ruff S rules; Bandit not installed locally.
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
