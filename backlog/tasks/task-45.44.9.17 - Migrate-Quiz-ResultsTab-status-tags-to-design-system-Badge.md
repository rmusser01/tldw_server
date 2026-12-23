---
id: TASK-45.44.9.17
title: Migrate Quiz ResultsTab status tags to design-system Badge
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
- https://github.com/rmusser01/tldw_server/pull/4394
- https://github.com/rmusser01/tldw_server/pull/4399
- https://github.com/rmusser01/tldw_server/pull/4400
- https://github.com/rmusser01/tldw_server/pull/4402
- apps/packages/ui/src/components/Quiz/tabs/ResultsTab.tsx
- Docs/Design/tldw_web_design_system_component_examples.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace attempt and per-question status tags in Quiz ResultsTab with shared Badge. Keep scores, passing thresholds, filters, and actions unchanged. Independent dev-based slice under https://github.com/rmusser01/tldw_server/issues/1666.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Completed and incomplete attempt badges and correct, incorrect, and unanswered question labels use the shared Badge and preserve score, localized copy, and non-color status cues.
- [x] #2 Cover passing, failing, and incomplete attempts and all three question states in focused tests.
- [x] #3 Clear the live ResultsTab Tag exception, verify independent landing with the three queued Quiz PRs, and track any retained stale row.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing shared Badge contract and domain-status guidance in Docs/Design/tldw_web_design_system_component_examples.md without changing a shared API or architecture rule.
Plan: extend tests and observe legacy Tags fail; migrate the four Tag render sites; verify the guard and commit replays; update PR and tracker.
Stage 1, audit: Done. ResultsTab had one live AntD Tag exception covering attempt and answer statuses. Removing its final baseline row conflicts with the queued ManageTab cleanup. Keeping it as a stale row allows all 24 landing orders with #4394, #4399, and #4400.
Stage 2, migration and review: Done. Both score outcomes retain distinct icons and add localized screen-reader labels without changing numbers or thresholds. Review tightened checks for the check/X icons and each numbered question row, including unanswered.
Stage 3, verification and publication: Done. Two regression cases first failed on legacy Tag markup. The Quiz and product-state guard sweep passed 410 tests; all 30 ResultsTab tests passed after final review adjustments. Guard: ResultsTab 0/1/0 to 0/0/1 (unbaselined/active/stale); global 76/22/27 to 76/21/28, with no changes outside the scoped row. ESLint: zero errors and no new warnings; package TypeScript: identical 12 unrelated dev diagnostics. English locale validation, Impeccable, and whitespace passed. No Python scope for Bandit; no real browser or screen-reader run. No user documentation changes required.
PR #4402 targets dev independently. The human-written Change summary gate is not waived. Deferred baseline cleanup and remaining OSCE work are tracked in #1666.
PR #4402 review follow-up: bun run verify:design-system-state exits 1 on dev and on this PR, with the same 76 pre-existing blocked findings outside ResultsTab. ResultsTab is 0 unbaselined / 0 active / 1 stale. The required CI aggregate passed; the repository-wide guard gate for closing the parent is still outstanding and tracked by #1666 and #1655.
The cleanup dependency is explicit: defer removal until #4394, #4399, #4400, and #4402 have landed. On dev 2207bf91ee, removing the ResultsTab row conflicts in both commit replay orders with armed ManageTab PR #4400 at 6c16a5f4b1. Keeping it allows this migration to land independently. The current badge render paths have focused regression tests; remove the temporary guard gap in https://github.com/rmusser01/tldw_server/issues/4403.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated ResultsTab attempt and per-question status tags to shared Badge in PR #4402. The live exception is cleared. Its stale baseline row remains pending the adjacent queued cleanup. The 410-test scoped sweep and final 30 ResultsTab tests passed.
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
