---
id: TASK-18657
title: Install the PostgreSQL Jobs schema once per process instead of for every JobManager
status: In Progress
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
- [ ] #1 A second JobManager for the same database in one process issues no DDL
- [ ] #2 Constructing JobManager while another transaction has read and then updates a jobs row neither deadlocks nor waits, once the process has installed the schema
- [ ] #3 A failed attempt is retried by the next JobManager, a database recreated under the same URL is provisioned again, and JOBS_PG_SKIP_SCHEMA_INIT keeps its behavior
- [ ] #4 The new tests fail without the fix and the Jobs suite has no new failures with RUN_JOBS=1
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The fix keeps the Jobs schema, the public JobManager API and JOBS_PG_SKIP_SCHEMA_INIT, and only stops one process from repeating an install it already completed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
