---
id: TASK-16188
title: Keep text typed into a new note while /notes?new=1 is handled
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
Finding R2-WRI-10 (P1, found during Phase 2 verification). The palette's "New note" and quick-capture links open /notes?new=1. The page handles that request only once the Notes owner is verified, about 1 s after the editor accepts typing. If the user had started typing by then, `startNewNote` saved the text as a separate note and emptied the editor mid-sentence.

Live trace (`ux-audit/notes-round2/out/p09c.json`, before the change):
- Request processed 960 ms after typing began, with no note selected and the draft dirty.
- The editor was reset 1.7 s later.

ADR check: none affected (ADR-142 consequence 2 zero-click capture is restored rather than changed).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Text typed into the new draft before the request is handled stays in the editor, and no second draft is started
- [x] #2 A request that arrives with no typing still starts a fresh note with the title focused (XP-06 tests unchanged)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesManagerPage.tsx`: only the request present in the address at load is special-cased, because only it can be handled late. When it arrives, no note is selected and the user is already engaged with the blank draft (dirty, or focus in its title or body), it counts as already satisfied: that draft is the user's new note.
  - Later requests (palette "New note" again) always start a fresh note.
  - A restored offline draft is not dirty (`applyOfflineDraft` clears the flag), so it gets a fresh note too.
- Follow-up after the first commit: a live e2e run showed the late request could also pull focus from the body to the Title, so the typed text landed in the Title. The first version also applied to every request, which would have ignored a palette "New note" while typing. Both are now covered by tests.
- Tests:
  - Vitest: `NotesManagerPage.stage28.note-address.test.tsx`, three R2-WRI-10 cases.
    - Typed text kept (red before: the editor was emptied).
    - Focus kept in the body (red before: focus moved to the Title).
    - A second request while typing still starts a fresh note (red against the first version).
  - Playwright: `e2e/ux-regression/notes-round2.spec.ts` R2-WRI-10. Before the fix, the same harness yanked the text in the LNK-02 run.
- Live: `out/p09c.json` after the change keeps "Trace typing one two three four five six" in the editor. The e2e passed 3 of 3 with `--repeat-each=3`.
- Found while verifying: a note with a title and an empty body is rejected by the server, and the UI shows the raw "String should have at least 1 character" message (R2-WRI-11, backlog).
- Neighbouring tests: CommandPalette.xp06 and option-notes-route-identity each have one failure that exists on origin/dev unchanged by this branch (stale command order; a source-string assertion that predates ADR-142's view props).
Verified the delayed draft focus and dirty-editor handling in the changed UI suite. Added the editor and title refs to the effect dependencies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Quick capture at /notes?new=1 no longer moves the first sentence into a separate note. Typecheck: no new diagnostics. Bandit: no Python touched.

Related, still open: R2-WRI-07. After a reload, an earlier session's last note can open in place of a new draft.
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
