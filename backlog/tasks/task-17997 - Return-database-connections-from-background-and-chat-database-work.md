---
id: TASK-17997
title: Return database connections from background and chat database work
status: Done
created_date: 2026-12-26 01:32
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035; the same on dev. On PostgreSQL, database work that runs on a background thread outside a ChaCha operation keeps its pooled connection for as long as the thread lives. Notes graph maintenance (every 5 seconds), saved chat turns and the daily Notes Trash purge all did this. Nine saved chats from three accounts used up the 20-connection pool, and every request after that, the health check included, waited and failed until a restart. Notes graph maintenance also stopped for good after one database error it did not expect.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A maintenance pass gives its connection back when it ends
- [x] #2 The live server keeps a stable number of held connections with several active users
- [x] #3 Saved chat turns and the Notes Trash purge give their connections back
- [x] #4 A database error in one maintenance pass does not end the maintenance
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follows ADR-080: each unit of work opens its own ChaCha operation. New PostgreSQL tests check that no connection is left; each failed before its fix. Live server with the restricted role: 27 of 27 saved chats succeeded with 0 connections held afterwards, and 0 or 1 held after every other check. The same gap in the Notes semantic workers, which are off by default, is TASK-17999. No documentation change: ADR-080 already states the rule.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes graph maintenance, saved chat turns and the Trash purge return their database connections, and maintenance survives a database error.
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
