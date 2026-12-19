---
id: TASK-16812
title: Adopt shared Notes Heading and Assist menus for keyboard access
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish #3132 N24 for the Notes editor toolbar by using MenuButton for both remaining action dropdowns.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both triggers expose expanded state and a relationship to their menu and focus the first enabled item.
- [x] #2 Escape restores trigger focus and choosing a heading or Assist action preserves editing behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse shared MenuButton focus behavior and ADR-142 Notes toolbar conventions.
Two red keyboard regressions. Vitest run --maxWorkers=2 NotesManagerPage.stage3.toolbar-metrics NotesManagerPage.stage10.ai-content-assist NotesManagerPage.stage40.advanced-editing-navigation NotesEditorHeader. src/components/a11y/__tests__/MenuButton.test.tsx NotesManagerPage.stage2.editor-modes passed 83 tests. Playwright Chrome exercised extracted triggers with test callbacks at 320/390/1280 px for Enter, Escape, ArrowDown, selection and focus return. Shared lint, strict and scoped TS, ratchet passed. Bandit had no Python to scan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reused MenuButton on Heading and Assist for consistent focus and expanded state, preserving editor action handlers.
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
