---
id: TASK-15642
title: Schedule the token_blacklist purge in authnz_scheduler
status: Done
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TokenBlacklist.cleanup_expired (token_blacklist.py:535) has no caller, so token_blacklist grows without bound; the session cap (TASK-15628) writes two rows per evicted JWT session. Schedule it in services/authnz_scheduler.py next to the session cleanup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The purge runs on the authnz scheduler on SQLite and PostgreSQL
- [x] #2 Rows are deleted only after their expires_at
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Done in the first pull request of the second account-lock burn-down (2026-12-03). AuthNZScheduler registers the job token_blacklist_cleanup (interval SESSION_CLEANUP_INTERVAL_HOURS, the session cleanup's; replace_existing, max_instances 1); the job calls TokenBlacklist.cleanup_expired. No new setting.
Limit: with DISABLE_AUTHNZ_SCHEDULER=1 the scheduler does not start, so the purge does not run, and it has no fallback (the session cleanup has one inside the session manager, the purge has none). Recorded under Known limits in ADR 104.
Verification (local; pull requests to dev run static checks only): tests/AuthNZ_SQLite/test_token_blacklist_purge_sqlite.py (a row past its expiry is deleted and a future one kept; AuthNZScheduler.start() registers the job with the session-cleanup interval, on the real APScheduler) and tests/AuthNZ/integration/test_token_blacklist_purge_postgres.py. Both SQLite tests fail on dev's scheduler. Security scan: ruff's S rules on the touched scheduler (its port of Bandit's checks; Bandit is not installed in the local environment, CI's security lane runs it): no finding. Docs: ADR 104.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Expired token_blacklist rows are deleted by the AuthNZ scheduler at the session-cleanup interval, on SQLite and PostgreSQL. Rows are deleted only after their expires_at. The purge does not run when the scheduler is disabled.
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
