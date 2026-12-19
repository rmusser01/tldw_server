---
id: TASK-16836
title: Share keyboard navigation between Chat model pickers
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 N24, the side panel picker should offer the same keyboard path from search and sort into model results as WebUI Chat. Keep typing and nested sort controls separate from model selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both pickers share ArrowDown entry and ArrowUp return without interfering with an open Sort list or modified shortcuts.
- [x] #2 The side panel names search and sort, reports expansion, restores focus after Escape or selection, and keeps the draft and favorite actions intact.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared keyboard utility and existing model controls. bunx vitest run --maxWorkers=2 form.model-validation ChatModelSelectorDropdown ModelSelect.explicit-selection useModelPickerOpenRequests menu-keyboard passed 118 tests. Shared hooks, strict TS, strict ratchet, scoped tsc, copy lint and five tests, diff checks passed. Bandit found no Python in touched paths. Mounted Chrome with fixture catalog at 320 and 1024 verified arrows, nested Sort, Escape, favorite, Enter selection, focus return and trigger toggle.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both Chat pickers share search focus and arrow navigation. The side panel names controls, preserves the draft and avoids reopening after keyboard selection.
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
