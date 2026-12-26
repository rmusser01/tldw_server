---
id: TASK-18040
title: Keep database and Redis passwords out of the scheduler migration command and
  other log lines
status: Done
labels:
- security
- logging
- scheduler
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The scheduler migration command logs the full SchedulerConfig.database_url, password included. Other log lines and one error message do the same with database and Redis URLs, and the existing URL maskers return the password for some URL shapes (a raw @, : or / in the password, or a password given as a query parameter). Follow-up to PR 6035, which fixes the scheduler startup line and the log sinks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 migrate up and migrate down write no part of the database password to the log
- [x] #2 The scheduler, AuthNZ and Redis URL maskers hide passwords that contain special characters or are given as a query parameter
- [x] #3 No log, print or raise in tldw_Server_API/app writes an unmasked database or Redis URL, except the line PR 6035 already changes
- [x] #4 Tests with made-up passwords fail before the change and pass after it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This is a local fix with one small helper, not a durable architecture decision.

Known dependency: with an unescaped / or ? in the password, core/Scheduler/backends/postgresql_backend.py still logs the driver error, which quotes part of the password. PR 6035 (a110aff43c6) already replaces those lines, so this change leaves them alone and should land after it.

Accepted limit: redis://FAKEpw:6379 (missing @) and an all-digit password without a host look like host:port and cannot be told apart.

Verification: new tests 113 passed; before the fixes 60 of the first 83 failed, then 12 and 2 of those added for review findings. Real migrate up/down with five made-up URLs: 1-2 leaking lines each before, none after. Jobs on PostgreSQL 191 passed; static lint suite 117 passed; ruff and mypy ratchets and bandit: nothing new. Failures seen in related suites also occur on the base commit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The scheduler migration command, the resource governor, the Redis factory, AuthNZ, Workflows and Jobs setup no longer write database or Redis passwords to the log or to error messages. All URL masking goes through redact_connection_url() in core/security_utils.py.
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
