---
id: TASK-15723
title: Add a Watchlist switcher with unread and health
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Watchlist selector shows names only, so a user with several lists cannot see which needs attention. From TASK-15695.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each Watchlist in the switcher shows its unread count and whether it has problems
- [x] #2 All watchlists shows every list with unread, problems and next run, and opens one
- [x] #3 Counts come from one request
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
GET /watchlists?include_summary=true, three grouped queries, tested on SQLite and Postgres. All watchlists is tab=all, so reload and Back keep it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The switcher shows unread and problems per Watchlist; All watchlists shows every list with its next run.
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
