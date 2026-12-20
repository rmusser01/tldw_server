---
id: TASK-16935
title: Research Radar Phase 4 authorized Workspace handoff and rehearsal
status: In Progress
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review Phase 3 at d5e2a762955 and implement Stage 4 of Docs/superpowers/plans/2026-12-20-research-radar.md in the existing worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 3 and record ADR assessment
- [ ] #2 Recover permitted papers through current Discovery and Media policies with owner-scoped receipts
- [ ] #3 Reauthorize and attach Workspace sources exactly once with individual outcomes
- [ ] #4 Provide accessible confirmation and retry in Watchlists
- [ ] #5 Exercise release gates, document deployment and record limits
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Proposed Docs/ADR/345-research-radar-workspace-handoff.md defines separate owner-scoped Media and attachment receipts across databases. Follow ADR-145, ADR-026, ADR-343 and ADR-344. Plan Docs/superpowers/plans/2026-12-20-research-radar.md Stage 4.
Phase 3 review found the latest-100 evidence window unsuitable for historical imports, missing UI bounds checks on evidence spans, and stale detail selection risk during navigation. Use exact retained pairs and guard rendering. Proposed ADR-345 covers cross-store recovery.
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
