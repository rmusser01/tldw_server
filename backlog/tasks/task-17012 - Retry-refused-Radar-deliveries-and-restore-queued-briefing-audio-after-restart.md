---
id: TASK-17012
title: Retry refused Radar deliveries and restore queued briefing audio after restart
status: Done
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review of TASK-16953 found that a delivery refused for lack of worker capacity is retired instead of retried, and that queued briefing audio has no consumer after a restart. Fix both, recheck task and ADR numbers against dev and open PRs, and keep the pilot paused.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A delivery refused before any adapter ran is retried by a later health sweep and sent at most once
- [x] #2 Queued briefing audio regains a consumer after a restart so its dependent delivery can run
- [x] #3 Record number collisions, dev conflicts and the remaining release gates without starting the pilot
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The fixes stay inside the worker ownership and delivery boundaries of proposed ADRs 343 and 344.

Delivery refused before any channel ran stays pending until a later health sweep. Health recovery also restores the workflows queue for briefing audio. Merged dev b2cc4bcd42d, then met two dev rules: the watchlists-portal class on the five Radar dialogs, and 277 Radar strings in 17 languages (machine-written, no native review). Results, number collisions and the four failures already on dev are in Docs/Runbooks/research_radar_rehearsal_2026-12-21.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Refused Radar deliveries are retried and queued briefing audio recovers after a restart. The branch is merged with dev b2cc4bcd42d and its suites pass, except four tests that fail the same way on dev. Release stays on hold for the screen-reader review, elapsed-time evidence, target deployment checks and pilot consent. Refused audio is tracked in TASK-17013. Task and ADR numbers need renumbering at landing. The pilot is still paused.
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
