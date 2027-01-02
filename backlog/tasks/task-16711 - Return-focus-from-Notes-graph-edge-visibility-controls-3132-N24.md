---
id: TASK-16711
title: Return focus from Notes graph edge visibility controls (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the graph toolbar's shared popover for edge checkboxes so Escape returns focus and leaving the group closes it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Escape closes only the inner group and returns focus to its icon button.
- [x] #2 Keep the group open between checkboxes and close on focus exit or outside pointer.
- [x] #3 Preserve translated labels, checkbox semantics and callbacks in keyboard and runtime checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing Notes graph disclosure with native checkboxes and the toolbar icon button.
Two initial tests reproduced Escape focus loss and failure to close on focus exit. Chromium at 320 px measured the left edge at -82 px before alignment, then 118 px with a 190 px panel. Chrome keyboard and fit checks passed at 320, 390, 768 and 1440 px. The WebUI test initially timed out before canvas load. Opening the source note explicitly and allowing local compilation time resolved setup. In apps/tldw-frontend, ./node_modules/.bin/playwright test e2e/workflows/notes-graph-suggestions.spec.ts --project=chromium --workers=1 --timeout=360000 --retries=0 -g 'keeps the graph toolbar' passed 1 test with fixture API at 1024 and 320 px. In apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 NotesGraphCanvas.graph-view NotesGraphToolbar.i18n NotesGraphWorkspace.view-mode NotesManagerPage.stage22.accessibility-regression chat-notes-color-classes.guard.test.ts passed 83 tests in 5 files. A parallel rerun timed out on the unrelated Browse tags modal after an earlier pass. Shared UI lint, strict TS, ratchet, scoped TS including Playwright and diff checks passed. No Python changes for Bandit. No native screen reader session.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared graph popover for edge visibility, preserve checkbox behavior and return focus on Escape. Align the trigger at the row end to keep the panel inside the narrow toolbar.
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
