---
id: TASK-16509
title: RPG - Reduce prompt processing latency as linked GM history grows
status: To Do
labels:
- rpg
- performance
- chat
dependencies:
- TASK-16506
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16506 eliminated client aborts, but 786 and 1171 token turns took 12.626 and 18.587 seconds in Chrome. Model prompt processing accounted for 9.968 and 10.621 seconds. Separate cold prefix evaluation, queue time and repeated GM instructions on 9931. Preserve the saved roleplay history, current session context and strict GM response contract.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Compare model timings and cache hits for multiple cold and warm turns using the same committed gameplay state and provider.
- [ ] #2 Evaluate ways to reduce repeated prompt work toward a sub-10-second response without dropping game context or weakening the saved-turn contract.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Observed after TASK-16505, TASK-16507 and TASK-16508. See Docs/superpowers/evidence/TASK-16506/README.md. The model endpoint and server cache configuration were left unchanged.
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
