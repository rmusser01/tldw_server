---
id: TASK-18657
title: Install the PostgreSQL Jobs schema once per process instead of for every JobManager
status: Done
labels:
- jobs
- postgresql
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every PostgreSQL JobManager() repeats the whole Jobs DDL, including ALTER TABLE jobs ADD COLUMN IF NOT EXISTS, which needs an ACCESS EXCLUSIVE lock. Several callers build a manager for each request or message, so the DDL deadlocks with a transaction that has read jobs and then updates it (seen in 2 of 2 live runs of TASK-18639). TASK-15880 serialized concurrent installers with an advisory lock but did not stop the repetition.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A second JobManager for the same database in one process issues no DDL
- [x] #2 Constructing JobManager while another transaction has read and then updates a jobs row neither deadlocks nor waits, once the process has installed the schema
- [x] #3 A failed attempt is retried by the next JobManager, a database recreated under the same URL is provisioned again, and JOBS_PG_SKIP_SCHEMA_INIT keeps its behavior
- [x] #4 The new tests fail without the fix and the Jobs suite has no new failures with RUN_JOBS=1
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The fix keeps the Jobs schema, the public JobManager API and JOBS_PG_SKIP_SCHEMA_INIT, and only stops one process from repeating an install it already completed.
Cause: the installer holds SHARE on jobs (CREATE UNIQUE INDEX IF NOT EXISTS) and then asks for ACCESS EXCLUSIVE in the same transaction (ALTER TABLE ... expired_lease_policy). A session that has read jobs and then updates it at that point closes the cycle. The new test reproduces SQLSTATE 40P01 deterministically on dev 3d40a6f7fbd.

Verification on private PostgreSQL 18 servers, Python 3.12, RUN_JOBS=1: full tests/Jobs 4490 passed, 4 skipped, 3 failed. The same 3 fail on unmodified dev (test_jobs_batch_renew_routing x2, test_retry_admission_fixture_registration) and PR 6094 repairs them. 37 files outside tests/Jobs that use Jobs on PostgreSQL: 1151 passed; 1 failed only because the test copy left out the frontend fixtures, and it passes in the full checkout. mypy and ruff ratchets, Bandit and pre-commit: no new findings. The function-size and env-read ratchets fail on dev for other modules; this change adds no breach. Its two env reads are recorded with a reason. Three independent review rounds; all findings fixed.

Known limits: a new process still installs once at its first JobManager, which can conflict with transactions in running processes; JOBS_PG_SKIP_SCHEMA_INIT=true avoids that. A dropped column is restored after a restart or a direct ensure_jobs_tables_pg() call. Creating a missing database does not work on dev either (psycopg.OperationalError is not caught); left unchanged as a separate task.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
JobManager installs the PostgreSQL Jobs schema once per process, URL and database. Later managers only check that it is still the same database, so they no longer deadlock with callers that read and then update jobs. Failed installs, recreated databases or tables, changed RLS settings and missing Slides indexes still lead to another install. While a Slides diagnostic is open only the audit is repeated, and it now sees all rows under RLS.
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
