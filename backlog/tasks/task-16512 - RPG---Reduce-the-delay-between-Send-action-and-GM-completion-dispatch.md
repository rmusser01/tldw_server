---
id: TASK-16512
title: RPG - Reduce the delay between Send action and GM completion dispatch
status: To Do
labels:
- rpg
- webui
- performance
dependencies:
- TASK-16510
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In TASK-16510 the four completion requests took 8.952, 6.910, 4.985 and 6.305 seconds but send-to-result took 17.023, 9.919, 7.602 and 13.421 seconds. Profile rules lookup, current chat reads, and acknowledged input writes separately from model work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Separate pre-dispatch request timings under normal polling and concurrent reads with the existing defaults.
- [ ] #2 Reduce unnecessary waits without changing evidence, history fences, idempotency or permissions, and compare real send-to-result timings.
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
