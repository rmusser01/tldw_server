---
id: TASK-18285
title: Let Watchlists and Evaluations run with the restricted PostgreSQL role
status: To Do
labels:
- security
- postgres
- watchlists
- evaluations
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With content in PostgreSQL, Watchlists_DB and Evaluations_DB create tables, policies and indexes the first time each process uses them. A serving role without CREATE is refused, also when an owner has already created everything. Split setup into an owner path and a read-only check, as Collections and Workflows already do, and add the owner step to the upgrade commands. Found in the review of PR 6035; older than that PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Watchlists and Evaluations work with a NOSUPERUSER NOBYPASSRLS role that has no CREATE right, after an owner has prepared the schema
- [ ] #2 The restricted role gets a clear error and changes nothing when the schema is missing or outdated
- [ ] #3 Docs/Operations/Phase_4_access_review.md lists the owner step and no longer names this limit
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
