---
id: TASK-16939
title: Research Radar Phase 5D ranking and Phase 5C review
status: In Progress
labels:
- research
- watchlists
dependencies:
- TASK-16938
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review citation watches, then implement RR-08 opt-in ranking for Updates under Docs/superpowers/plans/2026-12-20-research-radar.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review 5C and address reproducible issues
- [x] #2 Document permission scope, pilot gate and persistence decision
- [ ] #3 Support explicit feedback and reset, scoped to the owner and Watchlist
- [ ] #4 Compare held-out precision, include private Workspace similarity and novelty, and preserve chronological fallback
- [ ] #5 Deliver Updates UI, operator instructions and verification
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Proposed Docs/ADR/347-research-radar-ranking.md adds durable owner and Watchlist scoped judgments with reversible local, request-only scoring. ADRs 343, 344 and 345 govern identity, frozen selections and private Workspace access. Implementation plan Docs/superpowers/plans/2026-12-20-research-radar.md. No 30-day pilot results supplied, leave the operator gate closed by default.
Review reproduced a duplicate discovery when a new OpenAlex ID reused a non-seed DOI. Keep the unregistered work visible for review and exclude it from eligibility and run alerts. 12 citation integration tests passed. ADR-347 and the Phase 5D stages document feedback erasure, local title-only scoring and the temporal holdout.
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
