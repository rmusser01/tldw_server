---
id: TASK-17033
title: Show Research Radar ranking evidence and treat ties as no gain
status: To Do
labels:
- research-radar
- follow-up
dependencies:
- TASK-17053
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The ranking check compares ten held-out papers. Simulated random models passed it 62 to 71 percent of the time, so a pass says little.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The panel shows how many judged papers support the comparison
- [ ] #2 Equal precision falls back to date order
- [ ] #3 A simulation test records how often a random model passes
- [ ] #4 Tests cover a tie, a small gain and too few judgments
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
