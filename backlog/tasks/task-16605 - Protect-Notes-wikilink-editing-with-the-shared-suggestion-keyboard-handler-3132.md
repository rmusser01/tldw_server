---
id: TASK-16605
title: Protect Notes wikilink editing with the shared suggestion keyboard handler
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both Notes editors intercept modified arrows and Shift+Tab. Rich editing also treats IME confirmation as link selection. Keep keyboard navigation and dismissal consistent with Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve text composition, reverse tabbing, selection and newlines in both editors while keeping Enter and Tab selection and arrow navigation.
- [x] #2 Escape dismisses even a create-only offer without changing text. Verify editor and Chat regression coverage.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing keyboard and textbox contracts under ADR-142. All four new page tests failed before the fix and passed afterward. bunx vitest run --maxWorkers=2 NotesManagerPage.stage7.wikilinks NotesManagerPage.stage40 NotesManagerPage.ax03 NotesManagerPage.stage2.editor-modes NotesUxRemediation.adr142 useNotesWikilinks WikilinkSuggestionList useNotesFormattingKeys useComposerCombobox form.suggestions-combobox Playground.slash-commands.integration chat-notes-color-classes.guard.test.ts passed 134 tests in 11 files. Copy lint and 7 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint and diff checks passed. Chrome node /private/tmp/work604/browser.cjs passed 10 fixture cases using both clients at 320/375/768/1024/1920px with textarea and contenteditable. Simulated composition only, no OS IME. No Python changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both Notes editors preserve modified keys and composition, allow Escape to dismiss a create-only offer and share Chat suggestion navigation.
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
