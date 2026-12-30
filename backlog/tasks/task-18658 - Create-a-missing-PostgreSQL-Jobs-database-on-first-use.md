---
id: TASK-18658
title: Create a missing PostgreSQL Jobs database on first use
status: Done
labels:
- jobs
- postgresql
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ensure_jobs_tables_pg is meant to create the Jobs database when it does not exist and retry the install. With real psycopg that branch never runs: connecting raises psycopg.OperationalError, which the caught exception tuple does not include, so JobManager raises 'database ... does not exist'. The branch would also drop the query options of the URL (sslmode, host) from its maintenance connection. Found during TASK-18657; reproduced on dev 3d40a6f7fbd.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The first JobManager for a missing database creates and provisions it
- [x] #2 Only that error starts a creation; other psycopg errors, and a failed creation, are raised as before
- [x] #3 The maintenance connection keeps the URL's query options and the database name is quoted safely
- [x] #4 Processes that create the database at the same time all succeed
- [x] #5 The Jobs suite has no new failures with RUN_JOBS=1
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This makes an existing, documented-in-code branch work; no schema or public API change.
Cause: a failed connection raises psycopg.OperationalError, and ensure_jobs_tables_pg only caught builtin exceptions, so the creation branch never ran. Its maintenance URL also dropped the query options.
Branches from claude/jobs-pg-schema-once (TASK-18657), which has to land first.

Verification on private PostgreSQL 18 servers, Python 3.12, RUN_JOBS=1, at c0d8d612102 (later changes touch only docs and one test file, which passes again): full tests/Jobs plus the five files outside it that call the installer: 4665 passed, 4 skipped, 4 failed. Two are the known test_jobs_batch_renew_routing failures (PR 6094). The other two, test_jobs_sla_candidates[postgres] and test_webhooks_cursor_persist_and_resume_sqlite, were timeouts on a busy machine: both pass in two reruns on this branch and two on its base. test_retry_admission_fixture_registration, the third known failure, passed in the full run and fails in the reruns on both. ruff and mypy ratchets, Bandit and pre-commit: no findings. Two independent review rounds; all findings fixed or documented.

Known limits: the error is recognised by its English message, because a failed connection has no SQLSTATE; servers with other lc_messages still raise the original error. Names over 63 bytes are not supported. A process whose last install succeeded does not create the database again, but a newly started one does. Not tested on PostgreSQL 13 to 17.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The first JobManager of a process creates a missing PostgreSQL Jobs database, logs a warning with its name and installs the schema. Only that error starts a creation; other psycopg errors are unchanged, and a failed creation raises the original error with the reason as its cause. The maintenance connection keeps the URL options, and processes that create the database together all succeed. A process that already installed the schema does not replace a database that was dropped or renamed.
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
