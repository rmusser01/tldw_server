---
id: TASK-16199
title: Close the wikilink after + Create note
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
R2-LNK-05 (P3, new in Phase 2, pre-existing). "+ Create note" creates the note but leaves the typed `[[Title` unclosed in the source, in both Markdown and Rich modes.

ADR check: ADR-031 lossless Markdown. Only the active query is replaced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After + Create note the source contains [[Title]]
- [x] #2 Choosing an existing suggestion is unchanged
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesEditorPane`: the "+ Create note" row now runs through two small wrappers, one for Markdown and one for Rich. Each inserts `[[Title]]` with the existing apply function (`applyWikilinkSuggestion` / `applyRichWikilinkSuggestion`, given the typed title) and then starts the new note.
- `flushSync` commits the closed link before the leave-save, which reads the rendered draft.
- Choosing an existing suggestion is unchanged: it still goes straight to the apply functions.
- The list button is the only caller of `onCreateNote`, by mouse or keyboard, so both input paths are covered.
- Tests:
  - New stage7 test: after + Create note, the source is saved as `Plan: [[Brand new idea]]`.
  - It was red at first: the saved body was `Plan: [[Brand new idea`.
  - Without `flushSync` it stayed red, because the leave-save read the pre-insert draft.
- Checks:
  - stage7: 15/15.
  - 26 wikilink files: 361/361.
  - e2e notes-round2: 9/9, after the R2-VIS-02 journey was fixed in `ffd4f45529` for the WRI-04 default.
  - Typecheck: no new diagnostics.
- Live (`out/p13-markdown.json`, `out/p13-rich.json`): in both modes the source note is saved as `Plan: [[<target>]]`, and the new draft has the target title.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
+ Create note now leaves a closed `[[Title]]` link in the source note, in both Markdown and Rich modes. Bandit: no Python touched.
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
