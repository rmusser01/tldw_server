---
id: TASK-17013
title: Retry Radar briefing audio refused for lack of worker capacity
status: Done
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
- [x] #1 A Radar briefing whose audio was refused before submission is retried by a later health sweep
- [x] #2 A provider or generation failure is not retried automatically
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This extends the TASK-17012 handoff retry within the boundaries of proposed ADRs 343 and 344. Only trigger status queue_unavailable is retried, because enqueue_failed can mean the request was submitted. Retries continue about every ten minutes while no worker is available. The 23 test files using the changed modules passed 524 tests with one skipped (needs live ingestion); ruff, mypy and Bandit found nothing new.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Radar audio refused before submission keeps its handoff pending. A later health sweep queues the audio once and then its dependent delivery, from the same saved report. Uncertain submissions, missing configuration and provider errors still need an explicit retry.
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
