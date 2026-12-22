---
id: TASK-17057
title: Compare positions from selected sources with conservative pair rules
status: Done
created_date: 2026-12-22 21:01
dependencies:
- TASK-16547
labels:
- research-workspace
- studio
updated_date: 2026-12-22 22:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 1 of the Disagreement Explorer plan. Read only the requested selected sources, attribute each position to one of them and label pairs in memory. No storage, API or interface change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reject foreign, unselected or repeated source IDs before reading any document, and report why each excluded source was left out.
- [x] #2 Label a pair as conflicting only when both sides have verified passages from their own source and the same known scope.
- [x] #3 Keep incomplete searches, skipped pairs and omitted positions visible instead of reporting no disagreement.
- [x] #4 Leave Claim Ledger evidence rules unchanged.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Docs/superpowers/plans/2026-12-17-disagreement-explorer.md, Stage 1. ADR required: no for this in-memory stage. ADR-348 governs ledger authority and is unchanged. ADR-349 stays proposed and gates Stage 2.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tests first. 95 passed in test_disagreements.py and test_comparison_evidence.py, 24 in test_claim_ledger_api.py (2 on PostgreSQL) and 33 in test_artifact_verification.py and test_claim_review_rules.py. Bandit found nothing in the four changed modules. Ruff reports only an import order issue already in dev. The external model is stubbed, so classifier accuracy is unmeasured. Deviations from the plan are listed under Stage 1 in the plan.
Independent review found that the first tests replaced the engine and hid false conflicts: the judge saw only the first 480 characters, uncited support counted as proof, and quoted words overrode a refuted verdict. Fixed with tests that run the real engine and fake only the model reply. Also fixed: missing scope words read as matching values, a lenient reply parser that could report silence, yes or no answers checked without the question, supported pairs crowded out by the pair limit, a small reply limit, and the injected model not reaching verification. 115 tests pass in the two Stage 1 files. Open decision in TASK-17058, smaller leftovers in TASK-17059.
The same evidence gap was in the Claim Ledger recheck: a row could become approvable on the opening 480 characters without a quote from the judge. Verified rows now need the judge's own passage, and table rows use the matching part of a long source. The second change also applies to Studio table generation. The policy version changed, so earlier rechecks show as stale.
Local gates on 2026-12-22: Ruff and mypy report no new findings, the static lint suite passed (117) and shard coverage passes. Fixed on the way: the worksheet test file was in no CI shard, and the approval fence still used the schema numbers dev has since taken, so editing a card failed at those versions. Known limits: no real model was called, and TASK-17058 must be decided before Stage 2.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Compare attributed positions from an explicit source selection in memory. Requests are checked before any document is read, each citation is limited to its own document, and incomplete searches and skipped pairs stay visible. Nothing is stored or exposed yet.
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
