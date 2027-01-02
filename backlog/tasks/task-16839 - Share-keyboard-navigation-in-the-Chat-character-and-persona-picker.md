---
id: TASK-16839
title: Share keyboard navigation in the Chat character and persona picker
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 N24, give side-panel assistant search and results the same accessible keyboard path as the model picker. Preserve the Sort popup, favorites, and identity actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Search and Sort are named, the trigger exposes expansion, and plain arrows connect search with character and persona results.
- [x] #2 Escape and selection restore focus without reopening. Favorite activation does not select the character or lose focus on regrouping.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends existing Chat picker helpers and menu-keyboard behavior. bunx vitest run --maxWorkers=2 CharacterSelect character-picker-surface useModelSelector character-model-selection form.model-validation ChatModelSelectorDropdown ModelSelect.explicit-selection useModelPickerOpenRequests menu-keyboard passed 219 tests. Shared lint, strict TS, strict ratchet, scoped TS, copy lint and five tests, diff checks passed. Bandit found no Python in touched paths. Mounted Chrome with fixture data passed character and persona search, nested Sort, favorite regrouping, empty results, focus return and selection at 320 and 1024, and both model pickers at those widths including touch.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Named the side-panel assistant dialog and controls. Shared picker focus, navigation and favorite handling connect search to matching characters or personas while retaining setup actions.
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
