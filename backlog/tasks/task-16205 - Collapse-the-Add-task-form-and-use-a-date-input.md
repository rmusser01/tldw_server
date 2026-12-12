---
id: TASK-16205
title: Collapse the Add task form and use a date input
status: To Do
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
R2-TSK-04 (P2, M). The Add-task form is a permanent 4-row block, the due date is free text, and the target-note picker lists only the current page.

ADR check: ADR-039 Tasks scope; no change expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The form is collapsed behind Add task
- [ ] #2 Due date uses `<input type="date">`
- [ ] #3 The target-note picker searches the server
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
