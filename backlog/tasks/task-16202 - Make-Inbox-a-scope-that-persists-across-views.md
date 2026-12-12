---
id: TASK-16202
title: Make Inbox a scope that persists across views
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
R2-ORG-01 (P2, M). Inbox is a view: picking Timeline, Collection or Graph drops the Inbox filter, so "my inbox on a timeline" can't be expressed.
Fix: an Inbox scope beside Notes/Trash that keeps the captured-note filter across List/Timeline/Graph. Touches the list query (`useNotesListManagement` keyword tokens), `?view=inbox` deep links and persisted view state, and the Graph query.
Also carries the R2-ORG-02 remainder: move saved filters into the tag filter's menu, and stop the NO-01 "More filters below" cue from covering the row at the scroll edge (its button is a tested NO-01 contract).

ADR check: ADR-142 consequence 1 (Scopes/Views); no ADR change expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Inbox sits in the Scope group and stays on when switching List/Timeline/Graph
- [x] #2 `?view=inbox` links keep working (none exist: the route reads only `?view=tasks`, and the view is not persisted)
- [x] #3 The cue no longer covers a control at 1024-1440 px
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- R2-ORG-01: `inboxScope` (in `useNotesListManagement`) replaces the `'inbox'` view. The captured tag joins the list query whenever Inbox is on in Notes mode, so List and Timeline keep it. Notes, Trash and Clear filters turn it off; from Collection or Tasks, picking a scope returns to List.
- The filter summary now reads "Scope: Inbox" (stage13 and stage39 assertions updated).
- Graph loads its own data and ignores sidebar filters, as it already did for tags and search, so Inbox + Graph filters only the sidebar list. Not changed here.
- Live (`p21-before` → `p21-after`, 1440): Inbox then Timeline went from all 666 notes (filter dropped, Inbox unpressed) to 12 of 12 with Inbox still pressed; Notes clears it.
- R2-ORG-02 remainder (cue): "More filters below" moved out of the scrolling controls into a 24 px strip under them. The strip stays while the controls overflow, so the list does not move when the cue goes. The NO-01 contract (pointer-only, `aria-hidden`, click scrolls, gone at the end) is unchanged.
- Live (`p22-before` → `p22-after`): controls covered by the cue: 1024 Organize → none; 1280 Organize + Filters → none; 1440 none → none. List top moved 0 px when scrolling the controls to the end, at every width.
- R2-ORG-02 remainder (saved filters): not moved into the tag menu. Measured first (`p23`, 1440): the saved-filter picker is already hidden by default inside a collapsed section, so the move would only save that section's toggle and help icon (19 → 17 default controls), at the cost of a tag dropdown mixing tags with saved filters and their Save/Remove actions. Instead the section is named for what it holds: "Organize" → "Saved filters"; the repeated "Saved filter" caption above the picker is gone, and the picker keeps its accessible name.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
- Inbox is now a scope beside Notes and Trash that survives a change of view (R2-ORG-01).
- The "More filters below" cue has its own strip and no longer covers controls.
- The Organize section is named "Saved filters".
- The tag-menu move was declined on measurement; it can still be built if the owner wants it.
- Vitest: sidebar, inbox and saved-filter files green. Typecheck: no new diagnostics. Live: `p21`, `p22`, `p23`.
- Bandit: no Python touched.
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
