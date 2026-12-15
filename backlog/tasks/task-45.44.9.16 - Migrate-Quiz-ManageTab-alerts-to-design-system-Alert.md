---
id: TASK-45.44.9.16
title: Migrate Quiz ManageTab alerts to design-system Alert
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
- apps/packages/ui/src/components/Quiz/tabs/ManageTab.tsx
- apps/packages/ui/scripts/design-system-product-state-baseline.json
- Docs/Design/tldw_web_design_system_contract.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the five Quiz ManageTab product-state notices to the existing shared Alert. This independent dev-based slice follows #4394 and #4399 under https://github.com/rmusser01/tldw_server/issues/1666.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Quiz and question Undo, OSCE uncertain-create and station-list error, and bulk selection use shared Alert while preserving copy, announcement roles and action behavior.
- [x] #2 Focused regressions cover both Undo paths, OSCE reload and Retry, and bulk selection actions.
- [x] #3 The guard reports no live ManageTab Alert finding; remove only baseline rows that compose with PRs #4394 and #4399 in every landing order.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing Docs/Design/tldw_web_design_system_contract.md Alert pattern without changing a shared API or introducing a new architecture rule.
Plan: add and verify focused regressions; migrate the rendered alerts and merge-safe baseline rows; run targeted verification, check queue compatibility, and update #1666.
Stage 1, audit: Done. The dev baseline had five live unbaselined ManageTab Alert findings, zero active exceptions, and three stale rows. The row ending line-1747-1xm403l is retained because removing it conflicts with the neighboring GenerateTab cleanup. All six landing orders with #4394 and #4399 were verified with three-way Git replay of each commit.
Stage 2, migration and review: Done. Both Undo notices and bulk selection retain role=alert. The OSCE reload retains the existing focusable loading button inside shared Alert; keyboard tests cover a blocked repeated reload and retry after failure. Long undo labels wrap, and the question test verifies no delete request after the grace period.
Stage 3, verification and publication: Done. 412 tests passed across 52 Quiz, shared Alert, and guard suites. ManageTab guard 5/0/3 to 0/0/1 (unbaselined/active/stale); global 76/22/27 to 71/22/25 with no other changes. ESLint has zero errors, one fewer warning, and no new warnings. Package TypeScript still shows the same 12 unrelated diagnostics as dev. No Python scope for Bandit, no real browser or screen-reader run. No user-doc changes required. PR #4400 targets dev independently; the human-written summary gate is not waived.
Existing Undo behavior to follow up separately in #1666: question Undo is outside the open edit dialog, and completion of a previous quiz or question delete can clear the pending Undo for the next item. Neither handler nor modal placement was changed here.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated all five ManageTab notices to shared Alert, preserving both Undo flows, OSCE recovery, and bulk selection confirmation. All five live findings are cleared and two stale rows are removed. PR #4400 preserves one stale row for independent landing with #4394 and #4399; 412 tests passed.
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
