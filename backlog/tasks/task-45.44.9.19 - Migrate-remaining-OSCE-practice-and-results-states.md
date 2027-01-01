---
id: TASK-45.44.9.19
title: Migrate remaining OSCE practice and results states
status: Done
labels:
- design-system
- webui
- extension
- product-state
- quiz
references:
- TASK-45.44.9
- https://github.com/rmusser01/tldw_server/issues/1666
- https://github.com/rmusser01/tldw_server/issues/4403
- https://github.com/rmusser01/tldw_server/pull/4426
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared Ready label in OSCE practice and the shared EmptyState for unavailable OSCE result details. This is the final live slice of the Quiz product-state scope in https://github.com/rmusser01/tldw_server/issues/1666.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Practice uses the canonical Ready fallback while preserving the existing localization key and polite live region.
- [x] #2 Unavailable details use inline EmptyState only after loading ends.
- [x] #3 Focused tests pass and the owned guard scope has no live findings or stale rows.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing design-system state registry and EmptyState without changing a shared API or workflow.
On dev dce61a70cb, #4426 had already removed the three deferred baseline rows; verified and closed #4403. The only findings in the Flashcards, Quiz, and study flows scope were the OSCE Ready label and unavailable details placeholder. The implementation changes neither the translations contract nor request state.
Both regression tests failed against the old code. After migration, 423 Quiz and product-state guard tests passed, including 19 practice/results tests. The scoped guard went from 2 blocked / 0 active / 0 stale to 0 / 0 / 0; the global verifier still exits 1 (64 to 62 blocked, no new IDs). Baseline left untouched. No new lint warnings or errors and no TypeScript diagnostics in the changed files; package typecheck still reports 32 diagnostics elsewhere. Impeccable and whitespace checks passed. TSX only, no Python scan or browser test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated OSCE practice Ready to the shared registry and unavailable result details to inline EmptyState. Removes the final two live findings in the tracked scope without changing loading, requests, or state announcements.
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
