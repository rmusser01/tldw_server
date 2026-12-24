---
id: TASK-16206
title: Bring the Notes Dock to parity for conflicts and wikilinks
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- backlog/tasks/task-16200 - Notes-round-2-remaining-backlog-P2-P3.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-XS-02 (P2, M). Dock and /notes disagree: a 409 is a toast in the dock vs a diff bar in /notes; no wikilink autocomplete in the dock; "Keywords (comma-separated)" vs "Tags"; "Note title..." vs "Title"; "Untitled Note" vs "Untitled"; the dock is not zero-click; underscore locale keys (`option:notesSearch_taskIncompleteReconciliationWarning`) can never resolve.

ADR check: none expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The dock shows conflicts and wikilink suggestions the way /notes does
- [x] #2 Labels match /notes, and the underscore locale keys resolve
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Labels: the dock title and tags fields now read Title and "Tags, separated by commas", and have accessible names (Note title, Tags). An untitled note saves and lists as "Untitled note".
- Locale keys: 14 `t('option:notesSearch_x')` calls in NotesDockPanel, TaskActivityNotice and useNotesEditorState were flat keys no locale defines, so they always fell back to English. They now use `notesSearch.x`. One test asserted the old key and was updated.
- Zero-click: an empty dock shows its fields. Typing in the title or body starts a draft, and the body keeps focus while it does. The "Select a note from the archive" empty state is gone.
- Conflict: a 409 now shows the /notes conflict alert (`saveConflictExplained`, role=alert, "Note save status") with Compare versions. That opens the shared `NotesConflictDiffModal` with Keep my version and Use their version. The modal gained an optional `loadServerNote`, so the dock reads the server copy under its own account scope (`X-TLDW-Expected-User-ID`). Keep mine re-saves against the server's current version. Use theirs reloads the note through the dock's existing open path.
- Wikilinks: the dock reuses `WikilinkSuggestionList`, `useComposerCombobox`, `getActiveWikilinkQuery` and `insertWikilinkAtCursor`. It searches titles through `searchNotesByTitle` under the note's account scope, with a 200 ms debounce. An empty `[[` offers the archive list. The keys are Arrow keys, Enter/Tab and Escape; Escape closes the list, not the dock. `useNotesWikilinks` itself was not reused: it needs react-query, which the dock does not use (it reads the query client directly), and its requests are not account-pinned.
- `fetchNoteDetailSummary` and `searchNotesByTitle` take an optional request scope, so the dock calls services instead of hard-coding paths (shared-hooks lint stays at its baseline).
- Found and fixed on the way: the R2-LNK-03 caret anchor called `Range.getClientRects` unguarded. jsdom lacks it, so a Rich-editor test crashed (commit e4409d00c7).
- Found live, not by tests: store ids are typed `number` but are UUID strings, so "Use their version" passes the id through unchanged, as the archive does.
- Tests: 5 new (labels, type-to-start, [[ suggestion and insert, conflict keep, conflict take); 3 updated. All 10 dock files (76 tests) and the conflict and wikilink files pass. Typecheck: no new diagnostics. Shared lint: 0 failures. Import cycles: 0 new. The e2e notes-round2 spec now finds the dock title by its accessible name.
- Live (`p27-before` → `p27-after`, 1280, /chat): see the table below.
- Dark theme (`p27-dark`): the alert reads clearly. Use their version (`p27-take`, UUID note): the dock shows the server text and the alert clears.
- Bandit: no Python touched.

| Measure | Before | After |
|---|---|---|
| Empty dock | message only, no text area; 1 click on New before typing | fields shown; 0 clicks |
| Field placeholders | "Note title...", "Keywords (comma-separated)" | "Title", "Tags, separated by commas" |
| `[[Design note 56` | 0 suggestions | 1 suggestion, inserted as `[[Design note 561: summary memory signal]]` |
| Real 409 on Update | toast "Note was modified elsewhere. Reload and try again." | in-place alert with Compare versions; Keep my version saved the dock text |
PR #4728 comparison dialogs now authorize only the displayed server version, including in the Dock. Three regressions proved that later edits could be overwritten or a missing revision accepted. All passed in the 502-case UI run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The dock now uses the /notes words, starts a note when you type, suggests [[links]], and handles a save conflict with the same comparison. All of it runs under the dock's account-pinned requests.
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
