---
id: TASK-16195
title: 'Calm the Inspector: remember its state and hide empty sections'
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
R2-WRI-04 (P1).
- The Inspector opens on every note (about 320 px at 1440) and forgets that the user closed it (`useState(true)`).
- It shows "Reconcile now" with 0 tasks, an empty Sources box, and attachment-registry jargon.
- The default for new users is owner decision 4 (recommended: closed until the note has tasks, links or files). The rest is decision: none.

ADR check: ADR-142 Inspector; testids `notes-inspector-*` must stay.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Open/closed state persists across notes and reloads
- [x] #2 Reconcile is hidden when the note has no tasks; empty Sources is hidden
- [x] #3 Attachment copy is plain language when Sync storage is inactive
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Owner decision 4 approved 2026-12-11: closed by default, open when the note has tasks or links.
- `NotesEditorPane.tsx`:
  - The Inspector's open state is the user's last choice, stored in `localStorage['notes-inspector-open']`.
  - With no stored choice, it opens only when the note has tasks, manual links or backlinks.
  - Attached files don't trigger it, because their count lives inside `NotesAttachmentsPanel`. This is marked `ponytail:`.
  - "Reconcile now" needs at least one task.
  - Sources shows only when the note has provenance (or a restorable history). It used to show for any note with metadata.
- `NotesAttachmentsPanel.tsx`: the Sync-unavailable copy is in plain words.
- Tests:
  - New stage28 test: closed by default, then remembered across notes and remounts; no Reconcile and no Sources on a plain note. Red first. Each of the Sources and Reconcile assertions was also confirmed to fail when its fix is reverted.
  - The VIS-02 test now opens the Inspector first.
  - Seven files that test Inspector content (stage5, 6, 7, 21, 27, 40, connections-requests) start with the stored "open" choice.
  - e2e NE-03 (notes-wysiwyg) opens the Inspector before reading the outline. NE-03 then fails later, at its editor-in-viewport check after a TOC jump. The same failure happens at branch HEAD without this change, so it predates this slice.
- Checks: 32 related test files green (14 from the stopped full run plus 18 that mention Inspector content). Typecheck: no new diagnostics.
- Live (`out/p02d.json`, 1440):
  - Starts closed. The heavy note's editor is 906 px wide, up from 570 px (`p02-1440`).
  - Opened, the tabs are All, Links, Tasks and Files. Reconcile 0, Sources 0. The attachments copy is plain.
  - The choice holds across a reload and another note, and closing it is remembered too.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Inspector no longer takes about 330 px on every note, remembers the user's choice, and no longer shows empty boxes or registry jargon. Bandit: no Python touched.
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
