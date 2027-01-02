---
id: TASK-17024
title: Research Radar Phase 5E journal coverage and Phase 5D review
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17023
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review 5D and implement RR-08 Phase 5E from Docs/superpowers/plans/2026-12-20-research-radar.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 5D and address reproduced issues
- [x] #2 Document ADR assessment and the evidence and budget gates
- [x] #3 Measure journal misses, overlap and incremental coverage using validated identifiers
- [x] #4 Test DOAJ paging, rate limiting and incomplete captures without enabling unproven coverage
- [x] #5 Document decision, tests and rollout
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Docs/superpowers/plans/2026-12-20-research-radar.md (RR-08). ADR required: no. Preserve Docs/ADR/352-research-radar-monitoring-and-identity.md and Docs/ADR/356-research-radar-ranking.md. Local capture analysis introduces no outbound integration or durable runtime rule. First reproduce failure-path revocation, then validate journal evidence and document the provider decision.
A failed batch returned private counts after grant revocation. Reproduced failure and rejoined the post-ranking access and snapshot checks. 25 ranking and API tests passed, Ruff check and format clean, Bandit clean on ranking and tests (test assertions excluded). Design and decision: Docs/Design/Research_Radar_Journal_Coverage.md.
Added Helper_Scripts/research_radar_journal_coverage.py, tests/Research/test_radar_doaj.py, the simulated journal fixture and Docs/Runbooks/research_radar_coverage.md. The sample adds 1/4 by DOI and ISSN after deduplication and identifies one pipeline loss. A one-day backfill cannot satisfy a 30-day pilot. No real matched journal series or pre-agreed budget was available, so DOAJ remains unregistered. No live provider or runtime changes in 5E.
Verified 246 focused Research Radar and Watchlists tests, the sample CLI, Ruff lint and format on all five Python files, direct mypy on both helpers, fast local CI against ab340a35a25 and Bandit on all production and test changes (B101 excluded for tests only). No findings. Full repository suite and live pilot not run.
Renumbered from TASK-16940, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed Phase 5D outage-time access checks in 2317a9a0b4a. Implemented offline journal recall, overlap, pipeline loss and incremental budget review for RR-08. The simulated evidence blocks registration. Revisit DOAJ only with matched, representative captures and budget approval.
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
