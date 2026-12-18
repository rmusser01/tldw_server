---
id: TASK-16208
title: 'Owner decision: Escape in the editor'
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
R2-WRI-06 (P2). Escape in the editor moves focus to the active list row. That is the AX-03 contract (`ca3f27f75f`, tested by `NotesManagerPage.ax03`), and the round-2 review asked for Escape to only close popups.
Not changed in round 2 because it would break an accepted a11y contract. Decide: keep AX-03, or let Escape only close popups and offer another way back to the list (the skip link already exists).

ADR check: AX-03 accessibility contract.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The owner has decided, and the chosen behaviour is shipped or this task is closed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- 2026-12-11: the owner chose to keep AX-03. Escape in the editor keeps returning focus to the active list row. No code change; `NotesManagerPage.ax03` still pins it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Decision recorded: keep AX-03. R2-WRI-06 is closed as "won't change". Bandit: no code touched.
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
