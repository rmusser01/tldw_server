---
id: TASK-16938
title: Research Radar Phase 5C citation watches and Phase 5B review
status: In Progress
labels:
- research
- watchlists
dependencies:
- TASK-16937
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review RR-12 and implement RR-13/A10 from Docs/Product/Research_Radar_PRD.md and Docs/superpowers/plans/2026-12-20-research-radar.md
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review 5B and address reproducible issues
- [x] #2 Record scheduling and retention rules and extend existing per-owner monitors
- [x] #3 Preview and confirm bounded one-hop citing-paper watches from retained evidence
- [x] #4 Exercise duplicate suppression, partial coverage, restart, cancellation and provider coverage comparison
- [ ] #5 Support live and frozen cards and document operator gates and verification
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Proposed Docs/ADR/346-research-radar-citation-watches.md extends ADRs 343 and 344 with seed authorization and recurring citation baseline rules. Reuse ADR-018, ADR-026 and existing Watchlists scheduling.
Stage 5C. Use OpenAlex referenced_works for bounded publication windows. Keep Firecrawl Search offline for comparison until known-corpus evidence demonstrates incremental coverage. Review 5B passage identity and access before changes.
Phase 5B review reproduced a local DOI overriding contradictory nested provider metadata, and external passages from an arXiv match despite a conflicting DOI. Require agreement of overlapping identifiers. All 44 passage, API and Media handoff tests passed with Ruff and Bandit. Proposed ADR-346 documents the next scheduling gate.
A10 integration and Discovery coverage: 94 tests passed including authorization, stale proof after purge, request reservation across crash recovery, quiet baseline, overlap and suppression. Owner purge rotates a single opaque epoch. Matched-provider comparison accepts captured data; the simulated fixture exercises a capped Firecrawl response, missing arXiv page, date mismatch and biomedical cohort. No matched live captures or Firecrawl credentials were supplied. Real incremental coverage remains a rollout gate. See Docs/Runbooks/research_radar_coverage.md. Bandit clean across production, tests (B101 assertions excluded) and comparison helper.
Final 5B review caught two more resolver forms. Bare DOI, doi: prefix and doi.org URLs now share validation for passages, exploration and the comparison. Both new regressions failed before the fix. The combined passage, handoff, exploration and coverage suite passed all 81 tests. The offline CLI reported two of four baseline and three of four combined on simulated data. A real coverage benefit cannot be inferred.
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
