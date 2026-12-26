---
id: TASK-16639
title: Identify Trash actions and retain keyboard position when a note leaves Trash
  (#3132 N24 N25)
status: Done
labels:
- frontend
- notes
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make repeated Restore and Delete permanently controls distinguishable and keep focus on a safe control when a row disappears.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Trash buttons include full note titles in accessible names, use shared row action sizing and fit narrow widths.
- [x] #2 Return focus to the next or previous selection checkbox, or the visible list when empty. Do not override focus moved elsewhere.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing Notes list control scale and sidebar focus pattern. Five initial regressions covered action names and lost focus. Separate label translations drifted in a browser fixture and hidden text duplicated note titles. The final version shares each translated action string with its accessible name. bunx vitest run --maxWorkers=2 NotesManagerPage.nl05.bulk NotesManagerPage.stage8.trash-restore NotesManagerPage.stage16.bulk-actions NotesBulkActionsBar useNotesBulkRun InlineUndoBanner server-error-message.test useAntdMessage NotesManagerPage.stage16.bulk-add-tags NotesManagerPage.stage46.list-reliability NotesManagerPage.stage32.delete-undo chat-notes-color-classes.guard NotesManagerPage.ax03.keyboard-flow NotesManagerPage.ax05.offcanvas-list NotesSidebar notes-list-keyboard NotesListPanel NotesManagerPage.nl15.trash-polish NotesManagerPage.ns04.save-keeps-list passed 354 tests across 45 files. Playwright Chrome rendered NotesListPanel with simulated removal callbacks, WebUI and extension styles and a long translated label at 320, 390 and 1280px. Six scenarios verified accessible names, keyboard focus after removal, 13px text, touch sizing and overflow. No live deletion or manual screen reader listening. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint, 11 copy tests and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Identify Restore and Delete permanently by full note title. When the focused row leaves Trash, move focus to a neighboring checkbox or the empty list region while preserving any focus the user has moved elsewhere.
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
