---
id: TASK-17042
title: Add the promised recovery window before a Research Radar purge
status: To Do
labels:
- research-radar
- follow-up
dependencies:
- TASK-17053
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The PRD promises a recovery window after deletion. The code allows a purge immediately after archiving.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Either purge waits for the documented window or the PRD drops the promise after an owner decision
- [ ] #2 The dialog states when history is removed
- [ ] #3 Tests cover a purge inside and after the window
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
