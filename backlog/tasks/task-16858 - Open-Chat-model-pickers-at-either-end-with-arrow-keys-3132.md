---
id: TASK-16858
title: Open Chat model pickers at either end with arrow keys (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use shared keyboard handling on the model triggers in Chat and the side panel. Preserve ordinary search-first opening, dismissal, and focus safety.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ArrowDown and ArrowUp focus the first and last enabled menu items in each picker. Ignore modifiers and composing input.
- [x] #2 Escape restores the trigger, normal opening still focuses search and empty menus keep search usable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extracts the existing arrow trigger behavior for shared menu and search picker use. Six new cases failed initially. A Chrome Enter regression reproduced an additional native trigger click and two tests failed before reusing the compact picker guard. bunx vitest run --maxWorkers=2 ChatModelSelectorDropdown ModelSelect.explicit-selection useModelSelector useModelPickerOpenRequests MenuButton menu-keyboard MessageActionsBar CharacterSelect CharacterPicker passed 189 tests. Chrome Playwright exercised real full and compact picker components with controlled catalogs of 2 and 25 models, motion off/on, at 320/375/768/1024/1920 including touch contexts. Verified modified arrows, first/last focus, search on Enter and Space, Escape and focus return, last item visibility, selection without reopening and width. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests and diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both Chat model buttons open at either enabled end with unmodified arrows. Search stays available for empty menus and ordinary activation, and Enter no longer reopens the picker after selection.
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
