---
id: TASK-16024
title: The SQLite failed-attempt counter did not count, so the sign-in lockout did
  not work on SQLite
status: Done
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On SQLite, AuthnzRateLimitsRepo.record_failed_attempt_and_lockout compared the window's end, datetime(window_start, '+N minutes') (text with a space), with a bound ISO value (text with a T). The space sorts first, so the window read as ended and the count restarted at 1 on every attempt, except when the window's end fell on the next UTC date (the last minutes before UTC midnight). The sign-in lockout (MAX_LOGIN_ATTEMPTS 5, LOCKOUT_DURATION_MINUTES 15) uses this counter and so did not trigger on SQLite outside those minutes. Found while planning TASK-15641.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The counter counts inside its window on SQLite, restarts after the window ends, and counts across UTC midnight
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Fixed in the first pull request of the second account-lock burn-down (2026-12-03): both comparisons in rate_limits_repo.py now use datetime(?) on the bound value, the form the cleanup query of the same file already used. Tests: three in tests/AuthNZ_SQLite/test_authnz_rate_limits_repo_sqlite.py; on dev's code two of them fail with counts of [1, 1, 1, 1, 1, 1] and (1, 1). Behaviour change for SQLite deployments: five failed sign-ins now lock sign-in for that identifier for 15 minutes, as on PostgreSQL. That follows from the counter tests, the limit tests on SQLite (they read the lockout there) and the PostgreSQL sign-in lockout tests (the same route code); no test signs in on SQLite with wrong passwords yet, one follows in the next pull request of the burn-down. Recorded in ADR 104. Security scan: ruff's S rules on the touched code (its port of Bandit's checks; Bandit is not installed in the local environment, CI's security lane runs it): no finding in this task's files.
Changed on 2026-12-06 in the merge commit 418ca1aa0f (pushed from the owner's account): the two comparisons in the SQLite upsert now use julianday() on both sides instead of datetime(), because datetime() drops the fractional seconds, so an attempt less than a second after the window's end counted as the next attempt (a sixth, locking again) instead of starting a new window. A fourth test in the same file, test_failed_attempt_subsecond_after_lockout_expiry_resets_window_sqlite, covers it; with datetime() it gives a count of 6. The lockout row's locked_until is still compared as text at microsecond precision, so an attempt within half a millisecond of a lockout's end can still count as the next one; only five failures within half a millisecond of each other can reach that.
PR 2b of TASK-15682: the sign-in lockout test test_sign_in_locks_after_five_wrong_passwords now exists in tests/AuthNZ_SQLite/test_identity_write_limits_sqlite.py. Observed: on the rate_limits_repo.py from before #4383 (b825baa23b^1) the five wrong passwords answer [401, 401, 401, 401, 401] (the fifth is not 429); on current code the answers are [401, 401, 401, 401, 429], then 429 for the right password, with the other user unaffected.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The SQLite failed-attempt counter now counts inside its window, which is what the sign-in lockout stands on. The lockout over HTTP on SQLite is tested since PR 2b of TASK-15682: tests/AuthNZ_SQLite/test_identity_write_limits_sqlite.py::test_sign_in_locks_after_five_wrong_passwords.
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
