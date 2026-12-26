---
id: TASK-17861
title: Exempt admin_webhooks jobs domain from blocked-owner background pause
status: In Progress
labels:
- authnz
- jobs
- admin-webhooks
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add admin_webhooks to blocked_owners.PAUSE_EXEMPT_JOB_DOMAINS so system administrator webhook delivery jobs (admitted with owner_user_id=None) are never stalled waiting for the first blocked-owners snapshot or paused by user-account lock state. ADR required: no (aligns the existing admin_webhooks administrator Jobs domain with the established ADR-104 administrator-domain exemption).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 admin_webhooks is included in PAUSE_EXEMPT_JOB_DOMAINS in tldw_Server_API/app/core/AuthNZ/blocked_owners.py.
- [x] #2 SQLite and PostgreSQL JobManager acquire tests verify admin_webhooks claims immediately for blocked owners and while the first blocked-owners read is pending.
- [x] #3 Local CI fast checks and targeted Jobs acquisition tests pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — aligns the existing admin_webhooks administrator Jobs domain (canonical owner_user_id=None) with the established ADR-104 administrator-domain exemption. Verification: pytest tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_sqlite.py (26 passed) and Helper_Scripts/ci/run_local_ci.py --fast (all 7 gates passed: compileall, ruff diff-ratchet, mypy diff-ratchet, repo guards, bandit, static lint suite, pytest). Postgres acquire tests were skipped locally without TEST_DATABASE_URL/pg_jobs enabled.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added admin_webhooks to blocked_owners.PAUSE_EXEMPT_JOB_DOMAINS and updated SQLite/Postgres Jobs acquire tests to cover canonical admin_webhooks job admission and claim behavior while blocked_owner_keys() is pending or populated.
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
