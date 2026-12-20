---
id: TASK-16930
title: Implement Research Radar Phase 2 durable Watchlist monitoring
status: In Progress
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review Phase 1, record ADR-343 and implement Stage 2 of Docs/superpowers/plans/2026-12-20-research-radar.md in the existing Radar worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Record ADR, validate Phase 1 fixes and add owner-scoped migrations and identity reconciliation.
- [ ] #2 Collect bounded pages atomically with schedule fencing, replay, baseline and coverage.
- [ ] #3 Expose authorized lifecycle, matches and health behind an off-by-default capability.
- [ ] #4 Verify both supported backends where available, ordinary Watchlist regressions and Bandit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Docs/ADR/343-research-radar-monitoring-and-identity.md defines durable identity, monitoring and recovery boundaries under ADRs 003, 018, 026, 141 and 322.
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
