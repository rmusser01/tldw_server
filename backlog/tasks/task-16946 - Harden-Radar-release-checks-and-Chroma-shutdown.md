---
id: TASK-16946
title: Harden Radar release checks and Chroma shutdown
status: Done
labels:
- research
- watchlists
- embeddings
dependencies:
- TASK-17029
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review TASK-17029, fix Chroma manager teardown and prepare integrated deployment and keyboard and screen-reader checks without starting the pilot.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Protect finalization after module teardown and retain explicit close behavior
- [x] #2 Review release validation and address reproducible inconsistencies
- [x] #3 Prepare deployment and accessibility evidence and verify isolated checks while the pilot stays unchanged
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-20-research-radar.md. ADR required: no. Docs/ADR/095-coordinated-chroma-sdk-storage-lifetimes.md and Radar ADRs 352-354 cover existing boundaries. No new storage, authentication or delivery contract.
Review identified shutdown-time use of cleared contextlib, gaps in worksheet day reconciliation and Playwright keyboard actions that implicitly focus their targets. Verify corrected behavior against real manager lifecycles and isolated fixtures. Prepare an integrated candidate checklist with distinct manual accessibility evidence.
Reproduced the contextlib warning, missing-day and zero-slot reconciliation gaps, and keyboard focus loss after a dropped handoff response. A fresh Chroma process reopened a persisted record, closed and exited without a finalizer warning. 104 focused pytest checks, 12 handoff component tests and Chromium keyboard handoff in both fixture modes passed. Broader Chroma and worksheet suite 84 passed, one legacy skip, 15 xfailed and 2 xpassed. ESLint, Ruff and Bandit passed. Docs/Runbooks/research_radar_candidate_checks.md separates the offline queue replay from real deployment and A7 sign-off. Four private files unchanged. Fixture servers stopped.
Fast local CI passed against 1e4ff9dd3a1 including compile, Ruff and mypy comparisons, repository guards and Bandit. Checked runbook links. The release stays on hold for operator deployment, elapsed slots, real retention and assistive technology review.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed late Chroma finalization and handoff focus after interrupted imports. Rejected unexplained worksheet gaps, connected the managed schedule and real queue to the briefing regression, and prepared the integrated deployment and screen-reader record. No pilot activation or collection.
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
