---
id: TASK-15894
title: The workflow webhook retry worker does not run on a PostgreSQL content database
status: Done
labels:
- workflows
- postgres
dependencies:
- TASK-15683
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a PostgreSQL content database nothing retries a failed workflow completion webhook. The retry worker (services/workflows_webhook_dlq_service.py) reads its due rows through WorkflowsDatabase.list_webhook_dlq_due, which calls a helper, _fetchall_backend, that does not exist, so every pass raises. TASK-15683 repaired the same defect in list_webhook_dlq_all (the administrator's retry list, which the take-back sweep reads) and left the worker alone on purpose: with its read repaired the worker would run on PostgreSQL for the first time, and its path there has two more defects. It writes its next attempt time as UTC text without a zone into a TIMESTAMPTZ column, which a server east of UTC reads as already due, so all attempts go out back to back. And a PostgreSQL error is not in the exception tuple of its loop, so one database error ends the worker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a PostgreSQL content database the retry worker reads its due rows and retries a failed completion webhook, proven by a test that runs on both backends
- [x] #2 The next attempt time is stored with its zone, and a retry is not due before its backoff has passed whatever the database session's time zone
- [x] #3 A database error in one pass is logged and the worker goes on with the next pass
- [x] #4 The CHANGELOG says that webhook retries now work on PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-11-30 with the TASK-15683 pull request; found by that task's test of the retry drop on both backends and by the re-review of its fix round. Deliveries that failed while the worker could not run are still in workflow_webhook_dlq: decide whether the first working pass sends that backlog or drops rows older than a limit.
Fixed on dev by PR #3880 (merge f548f447db, 2026-12-07) (TASK-15721.1304/1305/1310). AC 1: the due read uses the backend row adapters; test_due_worker_and_paginated_admin_rows runs the worker on both backends. AC 2: the worker writes zone-aware ISO times (workflows_webhook_dlq_service.py:241,280), PostgreSQL compares TIMESTAMPTZ with NOW() (Workflows_DB.py:4129) and claims with NOW() + interval; test_due_selection_by_instant_around_midnight_and_with_offsets runs on both backends. AC 3: DatabaseError is in the worker's exception tuple and the PostgreSQL backend raises it for a failed query (postgresql_backend.py:1056); added test_dlq_worker_goes_on_after_a_failed_fetch (RED with DatabaseError removed from the tuple: the worker dies; GREEN on dev). AC 4: the CHANGELOG entry from TASK-15683 now says retries work on PostgreSQL. Backlog decision: deliveries that failed while the worker could not run are sent on its first passes within their remaining attempts, as #3880 shipped. Verified at origin/dev 30ac859c9d: test_webhook_dlq_recovery.py + test_webhook_dlq_worker.py 36 passed, 0 skipped (SQLite and PostgreSQL). Bandit: test and CHANGELOG only.
Review follow-up 2026-12-17: AC 3 did not fully hold. PostgreSQLConnectionPool.get_connection() without a timeout lets psycopg_pool.PoolTimeout (a psycopg.Error) escape unwrapped, and the worker's exception tuple did not catch it, so a pool checkout outage that outlasted one pass ended the worker for good. Fixed here: psycopg.Error joins _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS (workflows_webhook_dlq_service.py). test_dlq_worker_goes_on_after_a_failed_fetch now covers DatabaseError and PoolTimeout and asserts the 'DLQ fetch failed' warning; RED with the fix reverted (the PoolTimeout case fails), GREEN: test_webhook_dlq_worker.py + test_webhook_dlq_recovery.py 38 passed. get_connection itself is unchanged: other callers and four test files rely on the raw PoolTimeout.
PR E (TASK-15894's follow-up, with TASK-15902 note 3) holds a retry whose run lookup fails instead of delivering it (plan Ruling 9; test_dlq_survives_a_failed_run_lookup replaced by test_a_failed_run_lookup_holds_the_retry_and_the_worker_goes_on, both backends) and moves the exhausted sentinel to 9999-12-30T00:00:00+00:00 so a PostgreSQL session east of UTC can read the row (test_retry_is_not_due_early_in_a_session_east_of_utc; ADR 104 Known limits gives the UPDATE for rows exhausted with the old value). The blocked-owner read stays fail-open (ADR 104 Failing open). The backlog is sent with no age cutoff. test_due_selection_by_instant_around_midnight_and_with_offsets assumes a UTC server. Follow-up: TASK-17020 (the worker does not start when the content database is unreachable at app start).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The workflow webhook retry worker runs on a PostgreSQL content database since #3880. This closes the task with a test that a failed fetch does not stop the worker and corrects the CHANGELOG entry that still called the worker broken.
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
