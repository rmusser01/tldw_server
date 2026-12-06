---
id: TASK-15884
title: Repair Watchlists e2e specs
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
watchlists-demo-readiness drives dialogs that were removed and the ingest journey stops on the Notifications page object.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 watchlists-demo-readiness passes
- [x] #2 journeys/watchlist-ingest-notify passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The journey failed because the inbox needs a verified connection. Fixes the specs exposed: overdue runs were called No problems found, the run confirmation ignored the theme, deprecated antd props. Watchlists web specs 8 of 8, extension watchlists.spec 14 of 14.
Renumbered from TASK-15725, which dev also assigned.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Watchlists e2e specs pass against the current page.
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
