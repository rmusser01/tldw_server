---
id: TASK-15641
title: Per-user rate limits on password-checked endpoints and self-service email changes
status: Done
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A wrong current password is answered without any per-user limit on PUT /api/v1/users/me, PATCH /api/v1/users/me/profile (email change, TASK-15640) and POST /api/v1/users/change-password, so a signed-in session can guess the password. Successful self-service email changes are not limited either, and each one mails the previous address: an account can set its email to someone else's address and change it away again, repeatedly, to flood that inbox. Add a per-user limit on failed password checks shared by these endpoints, and a per-user cap on successful self-service email changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Repeated wrong current passwords on these endpoints are refused after a per-user limit, on SQLite and PostgreSQL
- [x] #2 The limit does not lock the account or affect sign-in
- [x] #3 A per-user cap on successful self-service email changes, 2 per 24 h (owner, 2026-12-03), on PUT /users/me and PATCH v1/v2 users/me/profile
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Done in the first pull request of the second account-lock burn-down (2026-12-03). core/AuthNZ/identity_write_limits.py: 5 wrong current passwords per user in 15 minutes, counted together for POST /users/change-password, PUT /users/me, PATCH /users/me/profile v1 and v2, the administrator's own profile PATCH, POST /auth/mfa/verify and POST /auth/mfa/disable (the last two are beyond the three routes the task names: they check the same password); then 429 with Retry-After, also for the right password. 2 successful self-service email changes per user in 24 hours, counted where the address is written; then 429 email_change_rate_limited. Criterion 3 said 'e.g. 5 per 24 h'; the owner set 2 on 2026-12-03.
Storage: the existing attempt counter and lockout row (AuthnzRateLimitsRepo) with attempt types current_password and email_change and identifier user:<id>, read and written on the request's own connection. A wrong password is answered with a returned response so that the request transaction commits and keeps the count (POST /auth/mfa/verify commits its own transaction and raises after it). The limits do not lock the account and do not touch sign-in. Constants, no setting, no schema change.
Limits recorded in ADR 104: someone with a session can keep these routes refused by repeating wrong passwords (sign-in, forgot-password, the lock and the take-back stay open to the owner); the administrator step-up check and PUT /admin/users/{id} on the administrator's own row are not covered; an account without a password is counted on /auth/mfa/verify; several identity.email entries in one PATCH count each write.
Verification (local; pull requests to dev run static checks only): tests/AuthNZ_SQLite/test_identity_write_limits_sqlite.py (8 tests), three tests in tests/AuthNZ_SQLite/test_mfa_login_sqlite.py, tests/AuthNZ/integration/test_identity_write_limits_postgres.py (the change-password limit, the count across the profile routes, the email-change cap and MFA disable, on PostgreSQL). On the code before the change the sixth wrong password is answered 401 or 403 and the third email change succeeds. Security scan: ruff's S rules on the touched code (its port of Bandit's checks; Bandit is not installed in the local environment, CI's security lane runs it): one false positive, S105/B105 on the constant WRONG_PASSWORD, annotated with nosec B105 for Bandit. Docs: ADR 104 and the AuthNZ API guide.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wrong current passwords are limited to 5 per user in 15 minutes across every self-service route that checks the current password, and self-service email changes to 2 per user in 24 hours, on SQLite and PostgreSQL. Both answer 429 with Retry-After. Neither locks the account or affects sign-in.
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
