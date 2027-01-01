---
id: TASK-16198
title: Explain an empty-body save in plain words
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-WRI-11 (P2, new in Phase 2). A note with a title and an empty body is rejected, and the error bar shows the raw validation text "String should have at least 1 character".

ADR check: none. Server validation is unchanged unless the owner wants title-only notes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Saving a title-only note either succeeds or explains in plain words what to add
- [x] #2 No raw Pydantic message reaches the UI
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- The server requires `content` with `min_length=1` on both NoteCreate and NoteUpdate (`notes_schemas.py:116,190`). That is left unchanged: the owner has not asked for title-only notes.
- `useNotesEditorState.saveNote`:
  - After the existing "Nothing to save" check, an empty body (`content.length === 0`, the server's exact rule) stops the save.
  - A manual save says "Add some text to save this note." Autosave skips silently.
  - Provenance restore is exempt.
  - The draft stays dirty, and the pagehide backstop still keeps it on the device.
- Tests: new stage1 test (warning shown, no POST). Red first.
- Checks:
  - 36 save, autosave and offline test files: 682 passed, 1 failed.
  - The failure was stage22 graph a11y. Its cause is R2-WRI-04 (it reaches Connections through the Inspector), fixed in `35411c8556`. That file now passes 4/4.
  - Typecheck: no new diagnostics.
- Live (`out/p12.json`): a title-only Save shows the toast, the raw Pydantic text appears 0 times, and no create request is sent, including by autosave over 6 s.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A title-only note now says what to add instead of showing a raw validation error, and the doomed request is never sent. Bandit: no Python touched.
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
