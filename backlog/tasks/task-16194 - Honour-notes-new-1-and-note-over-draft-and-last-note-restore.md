---
id: TASK-16194
title: Honour notes-new-1 and note= over draft and last-note restore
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
R2-WRI-07 (P1, raised from P2 in Phase 2).
- After a reload, `/notes?new=1` opened the previous session's last note and appended new typing to it (`ux-audit/notes-round2/out/p09.json` runs 2 and 4).
- After leaving a dirty draft, `?note=<id>` opened the recovered draft instead of the requested note.
- Untitled saved notes show "Note <uuid>" as the heading.

ADR check: ADR-142 route contract (`?note=`, `?new=1`); no ADR change expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An explicit ?new=1 always yields a blank draft, even after a reload with a previous session
- [x] #2 An explicit ?note=<id> opens that note; a recovered draft is offered, not substituted
- [x] #3 Untitled saved notes show "Untitled note"
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Root cause, found from the Phase 1 trace (`out/p09.json` runs 2 and 4, `out/p07a.json`):
  - The editor hook's "restore the initial offline draft" effect put a new draft left in the queue from the last visit back into the empty editor, even when the address named a note or asked for a new one.
  - That draft then synced as a new note, cancelled the requested open, and took over the address.
  - The last-note restore was not the cause: `hasActiveDraft` already guards it, which is why the XP-06 test passed.
- `useNotesEditorState.tsx`: new `skipInitialDraftRestore` option. The restore flag is reset whenever the account's draft storage key appears, so the skip is carried through the first account only; a later account switch restores as before.
- `NotesManagerPage.tsx` passes `sourceNoteId != null || Boolean(newNoteRequestKey)`. The draft stays queued and still syncs to the server, so nothing is lost; it just doesn't replace what was asked for.
- `NotesEditorHeader.tsx`: an untitled saved note reads "Untitled note", not `Note <uuid>`.
- Tests:
  - stage28: `it.each` over `/notes?new=1` and `/notes?note=12` with a seeded left-behind draft. Both were red without the fix.
  - Header: "Untitled note". Red before the change.
  - e2e: R2-WRI-07.
- Live:
  - `out/p07e.json`: the deep link after a dirty new draft opens the requested note, and the address holds.
  - `out/p09d.json`: `?new=1` runs 2 and 4 no longer append to the previous note.
  - Run 3 (bare `/notes`) reopens the last note by design (the route contract), so typing there goes into it.
- 20 offline and editor-hook test files passed (578 tests). Typecheck: no new diagnostics.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
An explicit `?new=1` or `?note=` now always gets what it asked for. A left-behind draft still syncs instead of hijacking the editor. Bandit: no Python touched.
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
