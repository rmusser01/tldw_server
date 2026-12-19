---
id: TASK-16888
title: Explain rejected Notes saves without exposing runtime details (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The editor appends arbitrary server validation messages to the accessible save error. Use shared recovery copy and protect unsaved edits when the server or account changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Handle structured scope changes, size limits and unknown rejections without raw details in Notes save status. Keep known title and provenance guidance.
- [x] #2 Verify draft retention, retry behavior and accessible feedback with hook, page and browser checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses shared error recovery and the existing Notes validation state. bunx vitest run --maxWorkers=2 useNotesEditorState.save-machine useNotesEditorState.saved-monitoring notes-save-machine NotesManagerPage.stage19 NotesManagerPage.stage47 NotesManagerPage.stage41 NotesManagerPage.save-state-machine server-error-message chat-notes-color-classes.guard.test.ts passed 355 tests after reproducing raw output in three red regressions. Playwright Chrome fixture with editor hook and extracted save alert, simulated 412/413/422 errors at 320, 375, 768, 1024 and 1920 px verified focus, draft text, copy control, safe messages and width. No live server. Strict and scoped TypeScript, strict ratchet, shared hooks, copy lint and 5 tests, diff checks passed. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Rejected Notes saves offer localized recovery without echoing raw runtime details. Account changes keep edits in the editor and no longer trigger offline retry for the legacy error code. Known title and provenance guidance remain available.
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
