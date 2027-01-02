---
id: TASK-16842
title: Open shared Notes and Chat menus and Chat reply actions with arrow keys (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let keyboard users open action menus directly at either end using the same trigger behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain ArrowDown and ArrowUp focus the first and last available action respectively, including after reopening.
- [x] #2 Modified keys and disabled triggers are ignored. Escape restores focus and click still opens at the beginning.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing menu and popover semantics are unchanged. bunx vitest run --maxWorkers=2 MenuButton MessageActionsBar NotesEditorHeader NotesListPanel NotesGraphInspector NotesEditorPane PlaygroundSendControl PlaygroundImageProviderMenu ChatHeader ServerChatRow RagSearchBar passed 312 tests. Shared hooks passed after removing the obsolete refs suppression. Strict TS, ratchet, scoped TS, copy lint, five copy tests and diff checks passed. Bandit found no Python in touched paths. Playwright with Chrome at 320 and 1024 verified both menus with arrows, Shift+ArrowDown, Enter, click and Escape, including repeat openings and no action activation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared trigger key handling and portal focus across Notes and Chat action menus. Preserved modified shortcuts and native activation.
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
