---
id: TASK-16025
title: POST /auth/mfa/disable answered 500 for a wrong password, and on SQLite for
  the right one too
status: Done
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
disable_mfa in endpoints/auth.py verified the password with the argon2 hasher directly; a mismatch raises VerifyMismatchError, which no handler of the route caught: an unhandled 500 instead of the 401 the code meant. With the right password on SQLite, MFAService.disable_mfa wrote through a second connection while the request transaction held the write lock, so the write failed after the busy timeout and the route answered 500: a user on SQLite could not turn MFA off. No test showed either: the only HTTP test of the route stubs the MFA service. Found by the plan reviews of TASK-15641.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A wrong password answers 401 and the right one turns MFA off, on SQLite and PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Fixed in the first pull request of the second account-lock burn-down (2026-12-03): the route verifies with PasswordService.verify_password, answers a wrong password with 401 'Invalid credentials' (counted by the TASK-15641 limit), takes the identity-write guard, and passes the request's connection to MFAService.disable_mfa(user_id, conn=...). Tests: test_mfa_disable_counts_wrong_passwords and test_mfa_disable_with_the_password_works in tests/AuthNZ_SQLite/test_mfa_login_sqlite.py, and test_mfa_disable_with_the_password_works_postgres in tests/AuthNZ/integration/test_identity_write_limits_postgres.py; on the code before the change the first raises VerifyMismatchError and the second answers 500. The wrong-password answer is tested on SQLite only; the route code is the same on both backends. Security scan: ruff's S rules on the touched code (its port of Bandit's checks; Bandit is not installed in the local environment, CI's security lane runs it): no finding in this task's files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
POST /auth/mfa/disable answers 401 for a wrong password and turns MFA off with the right one; the right-password path is tested on both backends, the wrong-password answer on SQLite.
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
