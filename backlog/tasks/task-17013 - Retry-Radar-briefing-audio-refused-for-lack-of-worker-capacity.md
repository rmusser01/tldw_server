---
id: TASK-17013
title: Retry Radar briefing audio refused for lack of worker capacity
status: To Do
labels:
- research
- watchlists
dependencies:
- TASK-17012
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the workflows queue has no worker capacity, trigger_audio_briefing returns queue_unavailable and the briefing handoff is retired. The audio, and the delivery that depends on it, then wait for an explicit stage retry. TASK-17012 fixed the same gap for delivery only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Radar briefing whose audio was refused before submission is retried by a later health sweep
- [ ] #2 A provider or generation failure is not retried automatically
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
