---
id: TASK-16954
title: Phase 17 format schema modules and verify full repository suites
status: In Progress
labels:
- testing
- maintenance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix remaining formatting, exercise full test selections with warning diagnostics, triage confirmed failures and document residual scope. ADR required: no. No change to module boundaries or test policy.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Correct schema formatting and check compatibility
- [ ] #2 Run repository suites and classify failures and warnings
- [ ] #3 Verify fixes and record remaining coverage and blockers
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan IMPLEMENTATION_PLAN_phase17_suite.md. ADR required: no. Reproduced I001 and reformat diffs in both schema modules. Ruff check and format clean after fixes. Running root pytest with both configured testpaths, local CI defaults and six xdist workers, and three Vitest selections.
Stage 1 complete. Ruff check and format clean for both Phase 16 modules, no differences in four model snapshots. Initial full pytest failed worker collection due to randomized IDs in ten modules. Replaced random parameter literals and sorted claim types. Six-worker full rerun passed collection. Parallel admin and shared UI follow-ups tracked in TASK-16955 and TASK-16956.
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
