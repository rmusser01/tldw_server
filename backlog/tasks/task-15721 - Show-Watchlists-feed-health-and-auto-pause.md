---
id: TASK-15721
title: Show Watchlists feed health and auto-pause
status: In Progress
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
- [ ] #1 A feed records its last successful check, and a check with nothing new resets its error count
- [ ] #2 An auto-paused feed says it was paused and why, and Resume starts it with no old errors or wait
- [ ] #3 A run whose feeds are all paused does not report success
- [ ] #4 Paused feeds appear in Needs attention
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
