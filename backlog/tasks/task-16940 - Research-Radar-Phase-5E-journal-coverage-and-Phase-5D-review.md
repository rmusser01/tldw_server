---
id: TASK-16940
title: Research Radar Phase 5E journal coverage and Phase 5D review
status: In Progress
labels:
- research
- watchlists
dependencies:
- TASK-16939
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review 5D and implement RR-08 Phase 5E from Docs/superpowers/plans/2026-12-20-research-radar.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 5D and address reproduced issues
- [x] #2 Document ADR assessment and the evidence and budget gates
- [ ] #3 Measure journal misses, overlap and incremental coverage using validated identifiers
- [ ] #4 Test DOAJ paging, rate limiting and incomplete captures without enabling unproven coverage
- [ ] #5 Document decision, tests and rollout
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Docs/superpowers/plans/2026-12-20-research-radar.md (RR-08). ADR required: no. Preserve Docs/ADR/343-research-radar-monitoring-and-identity.md and Docs/ADR/347-research-radar-ranking.md. Local capture analysis introduces no outbound integration or durable runtime rule. First reproduce failure-path revocation, then validate journal evidence and document the provider decision.
A failed batch returned private counts after grant revocation. Reproduced failure and rejoined the post-ranking access and snapshot checks. 25 ranking and API tests passed, Ruff check and format clean, Bandit clean on ranking and tests (test assertions excluded). Design and decision: Docs/Design/Research_Radar_Journal_Coverage.md.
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
