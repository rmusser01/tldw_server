---
id: TASK-16986
title: Carry the RocketNotes round 3 review follow-ups
status: To Do
labels:
- notes
- ux
- frontend
- tests
dependencies:
- TASK-16985
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up for the 34 CARRY items from the final whole-branch review of feat/notes-rocketnotes-remediation (Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md), plus two spec deviations the PR records. Each item is real but safe to ship after the branch; each becomes a tested change. Row numbers refer to the triage table in that review. ADR required: no.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 T1 #1: the 1024 px Inspector-closed test waits on the tasks request before asserting absence
- [ ] #2 T1 #2: a test proves a stored Inspector-open choice still opens at 1024 px
- [ ] #3 T3 #5: the Preview task checkbox has a 44 px hit area below sm
- [ ] #4 T3 #8: Preview task tokens skip inline-code spans and escape * and _ values
- [ ] #5 T3 #9: the 'sends no status' Preview test asserts after the request settles, not after a fixed 50 ms
- [ ] #6 T3 #10: a pane-level test shows ordered, quoted and CRLF task items render disabled
- [ ] #7 T3 #13: a dirty note whose lines shifted maps Preview rows to the right task
- [ ] #8 T3 #15: the stage7 Preview test uses fake timers so autosave cannot race it
- [ ] #9 T4 #17: the stage15 title-chip test queries by role, not antd internals
- [ ] #10 T4 #18: restore the test that a suggestion arriving over a typed title shows Apply / Keep current
- [ ] #11 T5 #19: the disabled Save & new menu item states why it is unavailable
- [ ] #12 T6 #23: a test checks WRITING_FOCUS_CLASS lands on the writing surface
- [ ] #13 T7 #25: a hook test covers a pendingJump set after mount (the /notes to workspace flow)
- [ ] #14 T7 #26: Preview link tests cover modifier clicks, //host and mailto: pass-through
- [ ] #15 T7 #27: page/cfi validation lives in one exported parseDocumentJump helper
- [ ] #16 T7 #28: excerpt and Ask source links build hrefs with the router's createHref so HashRouter cmd-click works in the extension
- [ ] #17 T8 #33: one exported isVersionConflict helper replaces the editor's duplicate check
- [ ] #18 T9 #37: the KnowledgeQA history source page shows only for positive integers
- [ ] #19 T9 #38: a test shows an invalid mediaId yields no Open source link
- [ ] #20 T10 #39: remove stage36 dead mocks and test Import notes… menu to file picker wiring
- [ ] #21 T10 #40: NotesActionsMenu tests cover Import, Markdown, CSV and JSON handlers, not only Sync folder
- [ ] #22 T10 #41: a test proves row checkboxes stay visible while any row is selected
- [ ] #23 T10 #43: remove the unused notesSearch.exportMenuTrigger key from all locale files
- [ ] #24 T11 #50: Clear search & filters sits beside the always-visible filter summary
- [ ] #25 T12 #53: a page test shows Continue opens the note through handleSelectNote
- [ ] #26 T13 #56: slash filtering also matches the translated command label
- [ ] #27 T13 #57: decide from the screen-reader check whether the slash count status mounts before the list opens
- [ ] #28 T14 #60: Insert answer is disabled whenever the editor is disabled
- [ ] #29 T14 #61: drop the 'as typeof DEFAULT_RAG_SETTINGS' cast in askNotes
- [ ] #30 T14 #62: the Rich-mode insert test makes Rich edits before inserting
- [ ] #31 T15 #66: endpoint tests cover a type-only source_ref_type filter and source_ref_id empty string returning 422
- [ ] #32 T15 #67: the stage2 touch-layout test mocks @/services/flashcards
- [ ] #33 T15 #68: the XP-14 header test QueryClient sets retry false
- [ ] #34 T15 #70: a Postgres store-level test covers the source_ref filters
- [ ] #35 M11: excerpt notes stop adding the internal media:<id> tag once the citation links back (RN-SRC-02)
- [ ] #36 M2: the flashcard count links to Review for that note's cards
- [ ] #37 UAT F3: below 1280 px, with Ask open, the note text keeps at least 120 px visible (drawer/overlay or collapsible editor chrome); measured 15 px at 1024x768 and 25 px at 390x844 on 2026-12-21
- [ ] #38 UAT F3: the 'Markdown + LaTeX supported' hint never draws over note text when the editor body is short
- [ ] #39 UAT O2: typing then deleting one character in a blank draft does not leave 'Unsaved changes' or trigger the save-changes modal on New note
- [ ] #40 UAT O3: a Preview attachment link opens the attachment with auth in split-origin setups (WebUI and API on different origins)
- [ ] #41 UAT O4: inserting an Ask answer whose only source is the current note does not leave a bare [1] with no Sources line
- [ ] #42 UAT O5: opening an EPUB excerpt link updates saved reading progress to the linked location
- [ ] #43 Ruling 30: a screen-reader check confirms the first Ask answer is announced when the preview chunk loads (live region revealed from display:none)
- [ ] #44 Re-review: closing the Add-to-note modal returns focus to a live control, not body
- [ ] #45 Re-review: TaskChecklistPreview 'Task: ...' label goes through t()
- [ ] #46 UAT re-check: at 390 px with touch, a note row's open button is at least 44 px tall (measured 20 px title-only, 38 px with a preview; unchanged from dev, where the button is text-height)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added 2026-12-21 from the Task 16 live UAT (uat-report.md F3, O2-O5) and the fix-wave re-review out-of-scope list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
