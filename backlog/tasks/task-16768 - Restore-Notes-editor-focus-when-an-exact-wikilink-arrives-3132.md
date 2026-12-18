---
id: TASK-16768
title: Restore Notes editor focus when an exact wikilink arrives (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A delayed title lookup can remove the focused Create note button. Keep the caret and keyboard access to the existing link when that happens.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Return focus to the editor when an exact result removes the focused action in Markdown and rich text.
- [x] #2 Keep the typed link intact until accepted and do not steal focus from other controls.
- [x] #3 Verify delayed results with Chromium and run frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend the existing Notes wikilink focus behavior without changing title lookup or storage.
Both editor modes initially lost focus in Vitest and Chromium after an exact title arrived. Vitest run NotesManagerPage.stage7.wikilinks WikilinkSuggestionList useNotesWikilinks useComposerCombobox chat-notes-color-classes.guard passed 77 tests. Playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium -g 'late exact title|Create note by keyboard|selected wikilink' --workers=1 --retries=0 passed all six cases. Shared UI lint passed on 7035 files, scoped UI TypeScript, strict TypeScript, strict ratchet and git diff --check passed. No Python for Bandit. Native speech checks remain separate.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the focused Create note button mounted until the editor regains focus when a delayed result matches the typed title. Partial matches preserve button focus. Enter can accept the existing note in both editors.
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
