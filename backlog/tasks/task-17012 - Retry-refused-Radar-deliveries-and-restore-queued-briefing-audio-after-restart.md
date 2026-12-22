---
id: TASK-17012
title: Retry refused Radar deliveries and restore queued briefing audio after restart
status: In Progress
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
- [ ] #1 A delivery refused before any adapter ran is retried by a later health sweep and sent at most once
- [ ] #2 Queued briefing audio regains a consumer after a restart so its dependent delivery can run
- [ ] #3 Record number collisions, dev conflicts and the remaining release gates without starting the pilot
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
