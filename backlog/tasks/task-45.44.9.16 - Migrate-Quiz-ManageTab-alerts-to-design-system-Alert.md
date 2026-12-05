---
id: TASK-45.44.9.16
title: Migrate Quiz ManageTab alerts to design-system Alert
status: In Progress
labels:
- design-system
- webui
- extension
- product-state
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the five Quiz ManageTab product-state notices to the existing shared Alert. This independent dev-based slice follows #4394 and #4399 under https://github.com/rmusser01/tldw_server/issues/1666.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Quiz and question Undo, OSCE uncertain-create and station-list error, and bulk selection use shared Alert while preserving copy, announcement roles and action behavior.
- [ ] #2 Focused regressions cover both Undo paths, OSCE reload and Retry, and bulk selection actions.
- [ ] #3 The guard reports no live ManageTab Alert finding; remove only baseline rows that compose with PRs #4394 and #4399 in every landing order.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing Docs/Design/tldw_web_design_system_contract.md Alert pattern without changing a shared API or introducing a new architecture rule.
Plan: add and verify focused regressions; migrate the rendered alerts and merge-safe baseline rows; run targeted verification, check queue compatibility, and update #1666.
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
