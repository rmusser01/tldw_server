---
id: TASK-16405
title: Give Rich and Markdown [[wikilink]] suggestions the same reach
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Findings R2-LNK-01 (P1) and R2-LNK-02 (P2).
- Rich: `[[` searched only the ~20 notes on the loaded list page, so `[[Long` offered only "+ Create note" while "Long-form manuscript draft" existed, inviting duplicates.
- Markdown: the server-backed search was there, but "+ Create note" never appeared when nothing matched.

ADR check: completes ADR-142 consequence 4 (wikilink combobox parity across editors); no ADR change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Rich [[query lists matching notes from the whole library through the same server title search Markdown uses
- [x] #2 A Markdown [[query with no matching title offers + Create note, as Rich does
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `useNotesWikilinks`:
  - The title search query falls back to the Rich editor's query (`setRichWikilinkQueryText`).
  - Exposes `serverWikilinkCandidates`, but only while server lookups are allowed (online, verified owner).
- `NotesEditorPane`:
  - Reports its Rich [[query and merges the server candidates into the Rich pool.
  - The Markdown list opens when a create option exists.
- Tests:
  - Vitest: `NotesManagerPage.wysiwyg-typing.test.tsx` (Rich, off-page title) and `NotesManagerPage.stage7.wikilinks.test.tsx` (Markdown create). Both were red before the change; the Markdown one was re-checked red by reverting only its line.
  - Playwright: `e2e/ux-regression/notes-round2.spec.ts` R2-LNK-02.
- Live (`ux-audit/notes-round2/out/p06b.json`):
  - Rich `[[Long` now lists "Long-form manuscript draft (10k words)" from page 31 of 31.
  - Markdown `[[Zebra quantum xyz` offers `+ Create note "Zebra quantum xyz"`.
- Found while verifying: typing straight after loading /notes?new=1 moves the text into a separate saved note and resets the editor (R2-WRI-10, new).
Renumbered from TASK-16187 on 2026-12-13: a task on dev took that id first. Commits made before then cite TASK-16187.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both editors now search the whole library and offer creation only for missing titles. 15 neighbouring wikilink, keyboard and inspector test files passed (180 tests). Typecheck: no new diagnostics. Bandit: no Python touched.

Known gaps:
- "+ Create note" still leaves the source text as an unclosed `[[Title` in both editors (pre-existing; backlog).
- The list is not yet caret-anchored (R2-LNK-03).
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
