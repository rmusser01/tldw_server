---
id: TASK-16604
title: Share suggestion keyboard handling and protect in-progress Chat text composition
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Slash commands in Chat and side panel mentions intercept IME confirmation, Shift+Enter and modified arrows before the editor can handle them. Share the selection logic and keep composition, text selection and newline input intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Neither Chat client selects, dismisses, navigates or submits during composition. Keep modified keys available to the editor.
- [x] #2 Keep normal arrow wrapping, Enter and Tab selection, Shift+Tab traversal and Escape behavior covered on the real forms.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Shares the existing textarea suggestion contract and lowers both ESLint file and function ceilings. The two real-form regression tests failed first when the old handlers consumed composition keys. bunx vitest run --maxWorkers=2 Playground.slash-commands.integration form.suggestions-combobox useComposerCombobox useSlashCommands ComposerTextarea composer-menus.active-visibility useTabMentions useComposerInput PlaygroundForm.openui-mode PlaygroundForm.pinned-fallback chat-notes-color-classes.guard.test.ts passed 156 tests in 12 files. Copy lint and 7 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint and git diff checks passed. Chrome node /private/tmp/work603/browser.cjs passed 10 cases with both client styles from 320 to 1920 px, the real slash and mentions menus, shared keyboard code and a fixture textarea. Verified simulated composition events, modified arrows, Shift+Enter newline insertion, wrapping, active descendant and Enter/Tab focus retention. No OS-specific IME or live screen reader tested. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share slash navigation across the main and side-panel Chat forms and use it for side-panel mentions. Leave in-progress composition, text selection and newline keys with the editor.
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
