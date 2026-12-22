---
id: TASK-17048
title: Bound Research Radar sweeps and evidence retention
status: To Do
labels:
- research-radar
- follow-up
dependencies:
- TASK-17053
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Each sweep opens every owner's store, and collected evidence has no retention limit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A documented retention limit removes old unreferenced evidence
- [ ] #2 Tests cover many idle owners and evidence held by a saved briefing
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The sweep part was fixed under TASK-17731: idle accounts are probed through a connection that is closed again.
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
