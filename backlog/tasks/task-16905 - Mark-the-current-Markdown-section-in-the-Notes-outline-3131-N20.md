---
id: TASK-16905
title: Mark the current Markdown section in the Notes outline (#3131 N20)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep writers oriented in long notes using the existing editor selection and outline offsets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Mark only the last visible heading at or before the Markdown caret, including duplicate names.
- [x] #2 Clear before the first section and on blur, and follow outline jumps without editing text.
- [x] #3 Verify with Notes integration tests and Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Derive an accessible section indicator from existing Markdown offsets and editor selection without changing storage or navigation.
The regression first failed with no current button. From apps/packages/ui, node_modules/.bin/vitest run --testTimeout=60000 --maxWorkers=1 NotesManagerPage.stage40.advanced-editing-navigation passed all 28 tests. Playwright Chromium on /notes with fixture API and configuration verified the intro, arrow keys across repeated headings, an outline jump, focus return, blur and unchanged text. Shared UI lint, strict tsc and ratchet, full WebUI typecheck, extension compile, backlog ID check and four backlog format tests passed. No Python edits for Bandit. Markdown caret tracking only. Preview scroll tracking and rich text are separate work.
Validate #5912 before requeue. Resolve the outline button conflict with #5893, preserve the current section styling and accessible state, and test with #5913 heading IDs. ADR-142 governs the Notes workspace. No new ADR is needed for styling based on existing cursor offsets.
Resolved the #5893 overlap by styling the active button from aria-current. Added split-view coverage after loading Markdown. All 29 navigation tests passed, as did 78 navigation and heading tests with #5893 and #5913 combined. Isolated Chromium fixtures using the outline markup, heading logic and compiled CSS verified the highlight, repeated headings, wrapping, blur and respective corner radii on dev and the combined tree. Strict frontend TypeScript and lint on both edited files passed. NotesManagerPage has 11 unchanged hook warnings. Bandit reported no Python in scope and no findings. https://github.com/rmusser01/tldw_server/pull/5912
Carbon review follow-up: preserved editorCursorIndex across first-save/autosave of a focused new draft via promotedDraftIdRef and cleared editorCursorIndex to null on unfocused note reloads in useNotesEditorState.tsx, narrowed [aria-current=location] CSS selector in NotesEditorPane.tsx, and added regression test coverage for first-save focus retention and Preview mode clearing.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Track the current Markdown section in editing and split view using heading offsets. Apply the visual highlight through aria-current, preserving row styles and clearing the indicator on blur or before the first heading.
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
