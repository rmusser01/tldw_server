---
id: TASK-17866
title: Compare PostgreSQL timestamps by instant in Media clones and workspace notes
status: In Progress
labels:
- backend
- postgres
- bug
- sharing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a PostgreSQL server whose timezone is not UTC, operation-owned Media clones fail with ConflictError because the logical-copy hash uses the session zone's offset, so one instant hashes differently from one session zone to another. Separately, workspace note reads mix a TIMESTAMPTZ and a TIMESTAMP last_modified in one CASE: reads and writes disagree about the zone on every server, and a non-UTC server shifts the stored UTC time.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The clone snapshot repository tests pass against a UTC and a non-UTC PostgreSQL server
- [ ] #2 A regression test runs the clone insert, replay and confirmation under a non-UTC session timezone
- [ ] #3 Clone hashes computed on UTC servers do not change
- [ ] #4 Workspace note reads and writes return the same last_modified on UTC and non-UTC PostgreSQL servers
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
