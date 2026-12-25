---
id: TASK-17920
title: Raise a recognisable DatabaseError when a PostgreSQL pool checkout fails
status: Done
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
- [x] #1 A checkout without a timeout fails with DatabaseError when the pool is exhausted or closed, without the driver message
- [x] #2 Opening a CharactersRAGDB on an exhausted pool raises CharactersRAGDBError
- [x] #3 Callers that recognised the raw psycopg error keep their behaviour
- [x] #4 Tests cover the pool and the ChaChaNotes open and fail without the change
- [x] #5 The error is a DatabaseError subclass that callers can tell from other failures, also through the Media DB wrapper
- [x] #6 Schedule lookups, feed writes and readiness do not report an outage as a missing schedule, a bad request or a schema problem
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This adds an exception subclass beside TransientContentionError in the same module; no contract, schema or dependency changes.

A plain DatabaseError was tried first. Callers that catch DatabaseError then read an exhausted pool as a missing schedule (404 or an empty list), a bad feed request (400) or a schema problem (readiness), and Claims had to tolerate every DatabaseError to keep tolerating the outage. So the checkout raises ConnectionUnavailableError, and the Media DB wraps it in MediaConnectionUnavailableError, which is both its own DatabaseError and the backend type.

ChaChaNotes needed no change: opening it already wraps the backend DatabaseError. No caller retried on the raw PoolTimeout.

Known limits: scheduler endpoints still answer a generic 500 in an outage, and Claims jobs still treat it as permanent. Both were so before. The data table job error code belongs to PR 6020 (TASK-17903), which is not merged.

Verification: each behaviour test failed before its change. Focused suites on the final code have 10 failures; 9 also fail on unmodified dev, and one (Hypothesis slow input generation under load) passes alone on both. Bandit and the commit hooks are clean, and the ruff and mypy ratchets report no new findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Every failed PostgreSQL checkout now raises ConnectionUnavailableError, a DatabaseError subclass, with or without a timeout and without the driver message. Schedule lookups, feed writes and readiness report the outage as an outage; Claims tolerates it as before without hiding other database failures.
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
