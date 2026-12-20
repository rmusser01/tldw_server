---
id: TASK-16933
title: Implement Research Radar Phase 3 daily reading and evidence cards
status: In Progress
labels:
- watchlists
- research
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review the Phase 2 code on 6cdddd76de0, then implement Stage 3 of Docs/superpowers/plans/2026-12-20-research-radar.md in the same worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Review Phase 2, resolve continuity issues and record the ADR assessment.
- [ ] #2 Provide localized academic setup, lifecycle and health in Watchlists and Workspace discovery.
- [ ] #3 Verify claims against versioned evidence and process budgeted opt-in analysis through Jobs.
- [ ] #4 Freeze, deliver and display daily briefings and live updates without duplicate entries.
- [ ] #5 Verify integration, regression tests, frontend and production Bandit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow ADR-343, ADR-094, ADR-141, ADR-026 and ADR-025. Assess daily selection ownership against existing occurrence receipts before implementation.
ADR required: yes. Extend the durable monitoring proposal from Docs/ADR/343-research-radar-monitoring-and-identity.md with Docs/ADR/344-research-radar-daily-selection.md for frozen selections, consistent evidence and publication. Follow ADR-094 Jobs authority, ADR-141 Watchlists cadence, ADR-025 model routing and ADR-026 egress.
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
