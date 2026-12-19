---
id: TASK-16655
title: Protect Chat and Notes command and navigation shortcuts during IME confirmation
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Some input methods send key code 229 with isComposing false. Keep these keystrokes from moving focus, navigating or running commands in shared palette searches.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both palettes preserve focus and selection during composition including key code 229 and captured shortcuts.
- [x] #2 Normal navigation, activation and dismissal still work after composition.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing composer IME guard to native keyboard listeners without changing any shortcut bindings or module boundaries. Five tests reproduced premature handling. bunx vitest run --maxWorkers=2 CommandPalette. HeaderShortcuts.test useKeyboardShortcuts. useComposerCombobox menu-keyboard passed 164/164 across 12 files. Chromium with a controlled HeaderShortcuts fixture preserved focus and active option through ten simulated composition events (ArrowDown, Tab, Enter, Escape, Ctrl+1 with isComposing and keyCode 229) and then accepted ArrowDown and Ctrl+1. No OS input method tested. Shared hooks lint, strict tsc, strict ratchet, scoped tsc, copy lint and git diff --check passed. No Python changes for Bandit or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep IME confirmation and candidate navigation available to the input method in command search, page search and shared shortcut dispatch.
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
