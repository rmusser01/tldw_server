---
id: TASK-45.44.9.15
title: Migrate Quiz CreateTab feedback alerts to the design system
status: Done
labels:
- design-system
- webui
- product-state
- quiz
references:
- TASK-45.44.9
- https://github.com/rmusser01/tldw_server/issues/1666
- https://github.com/rmusser01/tldw_server/pull/4394
- apps/packages/ui/src/components/Quiz/tabs/CreateTab.tsx
- apps/packages/ui/scripts/design-system-product-state-baseline.json
- Docs/Design/tldw_web_design_system_component_examples.md
- https://github.com/rmusser01/tldw_server/pull/4399
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue #1666 on an independent branch while GenerateTab PR #4394 waits. Migrate the five CreateTab product-state callouts to the shared Alert without changing draft persistence, dismissal, or OSCE requests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 CreateTab uses the shared Alert and preserves copy, legacy announcement roles, draft Restore/Discard, and dismissal.
- [x] #2 Focused behavior tests cover draft recovery, storage warning and orientation dismissal, and both OSCE shell states.
- [x] #3 Clear all five CreateTab guard findings and remove the two merge-safe stale rows; record the third for cleanup after #4394.
- [x] #4 Verify both landing orders with #4394 and record tests, guard, lint, TypeScript and Bandit applicability.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stage 1 audit: Done. Pinned dev 99edc59fe9 reports 5 unbaselined, 0 active, and 3 stale CreateTab rows. Scratch git merge-tree on the candidate baseline and #4394 at d71d80e81a conflicts in both orders if all three stale rows are removed. Removing the two info rows merges in both orders and produces the intended JSON. Keep the stale warning row ending line-1026-1cidq02 until #4394 merges. Stage 2: add RED coverage and migrate the callouts. Stage 3: run local verification, confirm the final Git trees merge in both orders, and publish an independent PR with evidence on #1666. ADR required: no; this adopts the existing shared Alert API and leaves all durable rules unchanged.
Stage 2: Done. Six regression cases failed on the legacy AntD callouts. The five states now use the shared Alert with their prior announcement role. Restore, Discard, dismissal/persistence, and OSCE handlers remain unchanged. Independent review tightened tests for Discard with persisted state, a warning that returns after remount, and the OSCE shell notification before the station request settles. A separate probe confirmed a pre-existing issue: the clean-form autosave effect can clear the saved draft on mount before pending recovery state applies. A second mount can then lose the draft. That persistence logic is unchanged and needs separate work.
Stage 3 local verification: Done. 82 tests across eight focused suites passed. CreateTab guard 5 / 0 / 3 to 0 / 0 / 1 (unbaselined / active / stale); area 25 / 1 / 11 to 20 / 1 / 9; full guard 76 / 22 / 27 to 71 / 22 / 25, with all unrelated entries unchanged. Git merge-tree on the tested source and tests with queued #4394 at d71d80e81a was clean in both orders, retaining both implementations and exactly the intended baseline rows. Keep the remaining stale warning row ending line-1026-1cidq02 until #4394 merges. ESLint: zero errors and the same three warnings. Package TypeScript: identical 12 unrelated diagnostics. Impeccable detector and whitespace passed; no Python scope for Bandit, no browser or screen-reader run.
Stage 3 publication: PR #4399 opened for review against dev. The committed migration passed Git merge-tree in both orders with the unchanged queued #4394 head.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated all five CreateTab notices to the shared Alert, preserving draft recovery actions, dismissal, alert roles, and OSCE flows. All five live findings cleared; two verified stale rows removed, one intentionally deferred so this PR can land independently of #4394 in either order. All 82 focused tests passed. The inherited mount-time draft persistence issue is documented and unchanged.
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
