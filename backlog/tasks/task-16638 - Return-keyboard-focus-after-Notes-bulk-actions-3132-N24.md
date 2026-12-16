---
id: TASK-16638
title: Return keyboard focus after Notes bulk actions (#3132 N24)
status: Done
labels:
- frontend
- notes
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep keyboard users oriented when clearing selection, dismissing failures, or retrying a request removes the focused action.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Return focus to the active list row or visible list region when the action disappears.
- [x] #2 Focus Retry on a repeated failure, preserve Undo focus, and respect focus moved elsewhere during a request.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the roving Notes list focus helper and the existing sidebar region. Four focus assertions failed before implementation. bunx vitest run --maxWorkers=2 NotesManagerPage.nl05.bulk NotesManagerPage.stage8.trash-restore NotesManagerPage.stage16.bulk-actions NotesBulkActionsBar useNotesBulkRun InlineUndoBanner server-error-message.test useAntdMessage NotesManagerPage.stage16.bulk-add-tags NotesManagerPage.stage46.list-reliability NotesManagerPage.stage32.delete-undo chat-notes-color-classes.guard NotesManagerPage.ax03.keyboard-flow NotesManagerPage.ax05.offcanvas-list NotesSidebar notes-list-keyboard passed 253 tests in 26 files. Playwright Chrome exercised the bulk bar in an isolated list fixture at 320, 390 and 1280px. Enter and Space covered repeated failure, moved focus, hidden sidebar, successful retry, Dismiss and Clear at each width. No manual screen reader listening. The initial ref prop caused react-hooks/refs errors. Resolving the enclosing sidebar at activation removed those errors with no suppression. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint, 11 copy checks and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
When a focused bulk control disappears, move focus to Retry, the active row or the visible list region. Leave Undo and user-chosen focus in place.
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
