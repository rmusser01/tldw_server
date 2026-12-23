---
id: TASK-16200
title: Notes round 2 remaining backlog (P2/P3)
status: Done
labels:
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The remaining round-2 findings with decision: none, after Phase 2. Source of truth: `Docs/Design/2026-12-11-notes-ux-review-round2.issues.json`, ranked in the report's "Improvements shipped" section.
- P2: R2-ORG-04 (Smart Rule save failure discards edits), R2-WRI-06 (Escape ejects focus), R2-TSK-03 (task jargon), R2-SAF-03 (positional diff), R2-ORG-05 (search arrow keys), R2-ORG-01 (Inbox as scope, M), R2-LNK-03 (caret-anchored suggestions, M), R2-LNK-04 (graph default focus, M), R2-TSK-04 (task form, M), R2-XS-02 (dock parity, M).
- P3: R2-WRI-05, R2-WRI-08, R2-SAF-04, R2-SAF-05, R2-TSK-05, R2-VIS-04, R2-VIS-05.
- Owner decisions, not in scope until decided: R2-ORG-02, R2-ORG-03, R2-WRI-03, R2-TSK-06.

ADR check: per item.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each item is either shipped with its finding ID in the commit, or split into its own task
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- R2-ORG-04 (Smart Rule save failure):
  - `updateMoodboardRules` resolves true only once saved, and `NotesCollectionControls` closes the form only then.
  - New NotesSidebar.collection-view test: it was red (the form closed) and is now green. Collection tests: 11/11. Typecheck: no new diagnostics.
  - Live (`out/p14.json`): a stale-version save returns 409, the "Could not update collection rules" toast shows, and the form stays open with the query kept.
- R2-ORG-05 (search arrow keys):
  - ArrowDown in the search box focuses the active result row, the same target AX-03 uses for Escape. It has no modifiers, and IME composition keeps its arrows.
  - ax03 test: it was red and is now green. It also checks that a composing ArrowDown keeps focus.
  - 15 search and keyboard files: 89/89. Typecheck: no new diagnostics.
  - Live (`out/p15.json`): typing "design" then ArrowDown focuses the first result row, and Enter opens it with focus in the note body.
- R2-WRI-06 (Escape leaves the editor): not changed. It conflicts with AX-03 (`ca3f27f75f`), an accepted a11y contract covered by `NotesManagerPage.ax03` ("returns to the row with Escape"), and the round-2 guardrails keep existing a11y contracts. Moved to the owner-decision list: keep AX-03 or let Escape only close popups.
- R2-SAF-03 (positional conflict diff; live choices):
  - `NotesConflictDiffModal` builds rows from the existing bounded line diff (`computeDiffSync`, `components/Media/line-diff.ts`, the `diff` package already in use). Removed and added runs are paired, and each side has its own line numbers.
  - Both choices stay disabled until the server copy is on screen, including when it fails to load; the conflict banner keeps both choices.
  - The previous server copy is cleared when the modal reopens.
  - adr142 tests (an insertion yields 1 differing line; disabled while loading and on failure): red, now green. Conflict tests: 34/34. Typecheck: no new diagnostics. Import cycles: 0.
  - Live:
    - `out/p16.json`: a server-side first-line insert plus a local appended line shows "2 differing line(s)", with rows aligned.
    - `out/p16b.json`: with the GET delayed by 2.5 s, Keep mine is disabled at open and enabled after the load.
- R2-TSK-03 (task jargon):
  - `NotesTasksWorkspace`: the row badge uses the filter's plain labels ("Needs review", not `ambiguous`).
  - "Reconcile" becomes "Re-check note", shown only on rows that aren't synced. The Inspector's Tasks tab keeps re-check for synced notes. This hides the chrome rather than adding an overflow menu.
  - Review panel:
    - The heading reads "Tasks that no longer match their note", and "Review drift" becomes "Review".
    - Each entry shows the task's text instead of `Task <id>`.
    - The six server reason codes (`both_changed`, `duplicate_marker`, `malformed_marker`, `marker_scope_mismatch`, `base_unavailable`, `missing_marker_base`) get plain sentences.
    - The action labels now go through t().
  - New adr142 test: red, now green. Task workspace tests: 42/42. Typecheck: no new diagnostics. Copy lint: 0.
  - Live (`out/p17.json`): 66 task rows, 0 Reconcile buttons (Phase 1 had one per row), 0 raw enums, filters "Any link / Synced / Unlinked / Needs review / Deleted".
  - Not seen live: this corpus has no unsynced tasks, so the badge and review panel are covered by the unit test only.
- R2-WRI-03 (chrome shifts the canvas mid-typing). Owner default: "chrome after first save".
  - Measured first (`out/p18-before-*.json`). After the R2-WRI-02 slices, the first keystroke shifted the canvas only at 1280 px (36 px); 390, 1024 and 1440 showed 0 px. The 1280 shift came from the header actions wrapping once Save & new and Study appeared.
  - The after-save reveal was built and tested. It moved the 1280 shift to the first save, and it hid Study, Generate title and the outline from drafts that cannot save yet (unverified owner, offline). 29 tests in 6 files covered those paths, including the unsaved-note flashcard handoff.
  - Shipped instead: the in-header Save & new moves from 1280 to 1440 px; below that it sits in ⋯, as at 1024. The reveal timing is unchanged (ADR-142 wording kept).
  - Live (`out/p18-final-*.json`): editor top and height are identical before typing, after the first key and after the save at 390, 1024, 1280 and 1440. A saved note at 1280 gains 36 px of canvas (396 vs 360).
  - `out/p02l-after.json`: Save & new is in ⋯ at 1024 and 1279 and in the header at 1440.
  - stage2 class test updated. The 6 affected files pass 111/111.
  - The after-save reveal remains available if the owner still wants it.
- R2-ORG-03 (one concept, many names). Owner default: "Smart collection / Matches automatically", and rename the reading-list page.
  - Notes:
    - "Edit/Hide smart rules" becomes "Match notes automatically" / "Hide automatic matching".
    - The two fields become "Match notes containing" and "Match notes tagged".
    - "Auto-matched" becomes "Matches automatically".
    - "Convert to Smart Collection" becomes "Convert to smart collection", and the create toast now says "smart collection".
    - The default saved-filter name drops its "Notebook" suffix (the tags, or "Saved filter").
  - Reading-list page: every code default already said "Reading List", but the English locale overrode it with "Collections". The `en` values for `collections:title`, its offline and beta lines, and `option:header.modeCollections` now say "Reading List". Singular, to match the code defaults, rather than the report's "Reading lists". Other languages are unchanged.
  - Tests: new collection-view test, red then green. The ORG-04 test uses the new field name. 11 collection and saved-filter files: 59/59. Typecheck: no new diagnostics.
  - Live:
    - `out/p19-after.json`: the /collections heading reads "Reading List", and the Collection view shows "Match notes automatically" with no "smart rule".
    - `out/p19b.json`: the pages menu shows "Reading List", and "Collections" appears 0 times.
  - Already failing before this branch, unaffected by the locale change: `src/components/Option/Collections` has 22 failures in 3 files (missing Router context; stale "Collections" text expectations), the same with the committed locale.
- R2-ORG-02 (sidebar concepts, overlays). Owner default: regroup.
  - The Views block is now three labelled groups (role=group): Scope (Notes · Trash), View (List · Timeline · Inbox · Graph), and a one-line "Go to: Collection · Tasks" in link style.
  - View and Go to are hidden in Trash.
  - The list pager wraps and uses `showLessItems`, as does the timeline pager.
  - Inbox stays in View until R2-ORG-01 makes it a real scope (its own task): placing it under Scope while it still behaves as a view would mislead.
  - Not done: moving saved filters into the tag menu, and the NO-01 "More filters below" cue. Its zero-height overlay still covers whichever row sits at the scroll edge (1024: the Go to row; 1280/1440: a section toggle), and its button is a tested NO-01 contract. Both are in the follow-up task.
  - Tests: new collection-view test, red then green. 16 sidebar and pager files: 135/135. e2e notes-round2: 9/9. Typecheck: no new diagnostics.
  - Live (`out/p20-before-*` vs `out/p20-after-*`):
    - Pager and page-size select overflowed the sidebar at 1024, 1280 and 1440 before; none do now.
    - Trash showed 8 view buttons before; now only Notes and Trash.
    - Groups present: Scope, View, Go to.
PR https://github.com/rmusser01/tldw_server/pull/5479 supersedes the earlier singular page label per the owner decision. Kept Reading List for the tab and actions. The public English header and untranslated beta notice still showed Collections. Both new regressions failed before the correction and all six page tests passed afterward. Shared UI suites against 1c962ff70f0 had 29 failures in 1,521 cases. After correction 1,497 passed and 26 failed in 1,523, all 26 matched baseline. Changed-source ESLint and copy checks passed. No new ADR needed for wording within the existing locale structure.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shipped with the finding ID in the commit:
- R2-ORG-04 (`9b76fcf640`)
- R2-ORG-05 (`dd6ecf3a9d`)
- R2-SAF-03 (`84daf348b5`)
- R2-TSK-03 (`a3da200b59`)
- R2-WRI-03 (`5369d81d44`)
- R2-ORG-03 (`22ab215a45`)
- R2-ORG-02 (`81b3dc63ee`, partial: the rest is in TASK-16202)

R2-TSK-06 shipped earlier as TASK-16201.

Split into their own tasks:
- R2-ORG-01 and the R2-ORG-02 remainder: TASK-16202
- R2-LNK-03: TASK-16203
- R2-LNK-04: TASK-16204
- R2-TSK-04: TASK-16205
- R2-XS-02: TASK-16206
- P3s (R2-WRI-05, R2-WRI-08, R2-SAF-04, R2-SAF-05, R2-TSK-05, R2-VIS-04, R2-VIS-05): TASK-16207
- R2-WRI-06 (conflicts with AX-03): owner decision, TASK-16208

Bandit: no Python touched.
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
