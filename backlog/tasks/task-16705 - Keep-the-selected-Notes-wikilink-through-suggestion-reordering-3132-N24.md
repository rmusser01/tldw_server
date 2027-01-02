---
id: TASK-16705
title: Keep the selected Notes wikilink through suggestion reordering (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A library result arriving above a keyboard choice can redirect Enter to a different note. Share Notes Dock selection by ID in the plain and rich editors.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A keyboard-selected target stays selected as earlier suggestions arrive in either editor.
- [x] #2 The active descendant and inserted link agree, and changing the query resets selection.
- [x] #3 Run browser, component and frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing useSuggestionSelection helper and existing link insertion rules in both editors. Rich text currently omits the ID even for duplicate titles. Cover this to ensure Enter links the selected target.
Both initial integration tests reported option 1 when the selected ID moved to option 2. From apps/packages/ui, vitest run --maxWorkers=2 NotesDockPanel useComposerCombobox NotesManagerPage.stage7.wikilinks WikilinkSuggestionList useNotesWikilinks wikilinks.test.ts passed 134 tests in 12 files. From apps/tldw-frontend, playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 -g 'late title search' passed 2 cases using delayed simulated API results. The tests verify query reset, active descendant, focus, reordered selection and insertion of the chosen duplicate by ID. Shared hooks, strict TS, ratchet, scoped TS, copy lint against origin/dev and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserve the chosen link by note ID in Markdown and rich text as library results reorder. Insert the selected ID in rich text when titles collide.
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
