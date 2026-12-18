---
id: TASK-16207
title: Notes round 2 P3 polish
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
The remaining P3 findings from the round-2 review: R2-WRI-05, R2-WRI-08, R2-SAF-04, R2-SAF-05, R2-TSK-05, R2-VIS-04, R2-VIS-05. Details and evidence in `Docs/Design/2026-12-11-notes-ux-review-round2.md` section 6.

ADR check: per item.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each finding is shipped with its ID in the commit, or closed with a reason
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
All seven shipped, one commit each. ADR check: none needed; no contract, schema or stored data changed. Bandit: no Python touched.

| Finding | Change | Live before → after |
|---|---|---|
| R2-WRI-05 | The provenance footer shows only when a note has an origin | "Editing: Manual" on a blank draft and a hand-written note → no footer (`p28`) |
| R2-WRI-08 | The formatting toolbar wraps at every width; the shortcuts button is hidden on coarse pointers | 390 px touch: Code cut off, 363 px of content in 338 → 11 of 11 controls visible, toolbar 48 → 76 px; shortcuts button shown → hidden (`p32`, both themes) |
| R2-SAF-04 | "Delete permanently" is a text button; Empty Trash gives the count in its label and confirmation, except during a Trash search, when the total is the filtered one | bordered red button → text; "Empty Trash" → "Empty Trash (43)", matching the server total (`p29`) |
| R2-SAF-05 | Deleting an attachment shows the shared undo notification; Undo restores with the etag the delete returned | not checked live: this server has no Sync file storage, so the panel lists nothing. Unit test only |
| R2-TSK-05 | The Tasks empty state says "Start a line with - [ ] in any note, or use Add task." | copy only, unit test |
| R2-VIS-04 | The three list checkboxes use surface, border and primary tokens | dark unchecked rgb(255,255,255) → rgb(23,26,31); light unchanged (`p31`) |
| R2-VIS-05 | `NotesToolbar.tsx` deleted; nothing imported it | n/a |
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The seven remaining P3 findings are shipped. R2-SAF-05 has unit coverage only, because the review server has no attachment storage.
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
