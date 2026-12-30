---
id: TASK-18658
title: Create a missing PostgreSQL Jobs database on first use
status: In Progress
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
- [ ] #1 The first JobManager for a missing database creates and provisions it
- [ ] #2 Only that error starts a creation; other psycopg errors, and a failed creation, are raised as before
- [ ] #3 The maintenance connection keeps the URL's query options and the database name is quoted safely
- [ ] #4 Processes that create the database at the same time all succeed
- [ ] #5 The Jobs suite has no new failures with RUN_JOBS=1
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
