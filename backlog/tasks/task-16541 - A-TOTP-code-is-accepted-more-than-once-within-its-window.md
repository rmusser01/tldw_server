---
id: TASK-16541
title: A TOTP code is accepted more than once within its window
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the live check of 2026-12-15 (TOTP note, live-c/report.md line 164; investigation inv-L-totp). A TOTP code stays valid for its whole window and can be reused at sign-in and on emailed links.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A TOTP code accepted once (at sign-in, on an emailed link, or turning MFA on) is refused at /auth/mfa/login and /auth/magic-link/verify for the rest of its window, answered as a wrong code, on SQLite and PostgreSQL.
- [x] #2 Concurrent uses of one code sign in at most once.
- [x] #3 ADR 104's known limit is removed and the API guide says a code works once.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — F4 adds a guard inside ADR-104's accepted design and removes the known limit the ADR states; its rationale is unchanged, as with the earlier in-place amendments listed on its Related task line. F1-F3 are client defects.
Tests: test_mfa_code_reuse_sqlite.py (T1, T2), test_mfa_code_reuse_postgres.py (T1, T2, test_a_time_step_is_recorded_once_when_two_sign_ins_race_pg), test_auth_endpoints_extended.py::test_mfa_login_grants_nothing_when_the_code_cannot_be_recorded; SQLite/unit set 157 passed, PostgreSQL set 90 passed; admin-ui real-backend local-enrollment.spec.ts 1 passed. Walk-through L4: one code 200 at /auth/mfa/login, 401 Invalid MFA token on a second challenge, 401 mfa_invalid on a new link. Commits: the F4 commit, the docs commit and the final-review fixes on fix/authnz-dev-findings (PR L). Environment skips: bandit and mypy are not installed in the shared venv; ruff --select S on the changed app files shows no new finding; CI's security and backend-required lanes run bandit and mypy.
Review fixes: honored explicitly injected self.db_pool in MFAService.record_totp_step, short-circuited replayed TOTP codes in _mfa_code_valid instead of falling through to verify_backup_code, and replaced fixed sleep(0.3) with pg_locks polling in test_mfa_code_reuse_postgres.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A TOTP code signs in once: its time step is recorded atomically in failed_attempts (user:<id>/totp_step, a monotonic upsert) before the code is accepted at /auth/mfa/login, on an emailed link or when turning MFA on, so a reuse within its window is answered as a wrong code. No schema change. ADR 104's known limit is removed and the API guide says a code works once.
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
