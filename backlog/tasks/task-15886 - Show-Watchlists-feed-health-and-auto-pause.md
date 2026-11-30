---
id: TASK-15886
title: Show Watchlists feed health and auto-pause
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Feeds are switched off after 10 failed checks with only a log line. Checks that find nothing new do not reset the error count, a run of unreadable articles counts as a failed check, and switching a feed back on keeps its old errors and wait. From the Watchlists UX review (TASK-15695).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A feed records its last successful check, and a check with nothing new resets its error count
- [x] #2 An auto-paused feed says it was paused and why, and Resume starts it with no old errors or wait
- [x] #3 A run whose feeds are all paused does not report success
- [x] #4 Paused feeds appear in Needs attention
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR-116. The limit already existed but only set active to 0 and logged. Verified live: a feed at nine failures was paused as paused:404 by its tenth, shown in Feeds, Feed health and Needs attention. Also fixed: Check now called the pausing check a success; reports counted paused feeds as checked. Known: an article that cannot be read is recorded again on every run, which inflates unread counts; that predates this task and is unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Feeds pause visibly after repeated failed checks, say why, resume clean and show their last successful check; a run with only paused feeds fails.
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
