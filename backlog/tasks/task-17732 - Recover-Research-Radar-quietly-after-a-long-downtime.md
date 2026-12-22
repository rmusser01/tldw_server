---
id: TASK-17732
title: Recover Research Radar quietly after a long downtime
status: To Do
labels:
- research-radar
- follow-up
dependencies:
- TASK-17731
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a long downtime Radar replays every missed day, one per minute, before today's briefing. A monitor in an archived Watchlist can log a deferred warning every minute while another monitor of the same owner has work. Watchlists appear as bare numbers in the paper search selector.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After several missed days, older slots are recorded as missed and only the latest is collected, without losing papers
- [ ] #2 A monitor in an archived Watchlist logs no repeated warning and recovers when restored
- [ ] #3 The paper search selector names the Watchlist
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
