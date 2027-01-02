---
id: TASK-16767
title: Make Create note reachable from Notes wikilink suggestions by keyboard (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The editor dismisses suggestions as focus leaves, and Tab accepts an existing match. Provide a keyboard path to Create note for new link titles in both editors without breaking matching note selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reach and activate Create note when the query has no exact match, with or without other suggestions.
- [x] #2 Keep existing link acceptance, Escape and focus exit behavior in Markdown and rich text.
- [x] #3 Exercise real keyboard input in WebUI and run focused and frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing suggestion controls and editor selection within Notes.
Both editors initially failed to focus Create note after the last match. Vitest run NotesManagerPage.stage7.wikilinks WikilinkSuggestionList useNotesWikilinks useComposerCombobox chat-notes-color-classes.guard passed 75 tests across five files. Playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium -g 'Create note by keyboard|selected wikilink' --workers=1 --retries=0 passed four cases, including checking saved source markup. Shared UI lint passed on 7035 files. Scoped UI tsc, strict TypeScript, strict ratchet and git diff --check passed. No Python touched for Bandit. Native screen reader listening remains manual.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Down Arrow reaches Create note after the last suggestion. Tab reaches it when no notes match. Arrow Up returns to the editor, Escape dismisses, and leaving the controls clears suggestions. Both editors close the source link before opening the new draft.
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
