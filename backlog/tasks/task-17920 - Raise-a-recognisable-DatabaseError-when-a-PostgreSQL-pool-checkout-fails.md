---
id: TASK-17920
title: Raise a recognisable DatabaseError when a PostgreSQL pool checkout fails
status: In Progress
labels:
- database
- postgresql
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PostgreSQLConnectionPool.get_connection converts driver errors to DatabaseError only when a timeout is passed. Without one, a raw psycopg_pool.PoolTimeout escapes, so callers that catch DatabaseError skip their handling. CharactersRAGDB.__init__ then fails with the raw error, whose text can reach the owner of a data table job. Found in the reviews of PR 6020 (TASK-17903).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A checkout without a timeout fails with DatabaseError when the pool is exhausted or closed, without the driver message
- [ ] #2 Opening a CharactersRAGDB on an exhausted pool raises CharactersRAGDBError
- [ ] #3 Callers that recognised the raw psycopg error keep their behaviour
- [ ] #4 Tests cover the pool and the ChaChaNotes open and fail without the change
- [ ] #5 The error is a DatabaseError subclass that callers can tell from other failures, also through the Media DB wrapper
- [ ] #6 Schedule lookups, feed writes and readiness do not report an outage as a missing schedule, a bad request or a schema problem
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
