---
id: TASK-16197
title: Do not show No notes yet while the account is still being verified
status: To Do
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-ORG-06 (P2, new in Phase 2). While owner verification is in flight, the sidebar shows "NOTES 0 TOTAL" and the "Getting started / No notes yet" card to a user with 600+ notes. Seen in `ux-audit/notes-round2/shots/p04c-dark-tasks-error.png` and `p07c-open-in-notes-save-after.png`.

ADR check: none.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The list shows a loading state until the first fetch for the verified owner settles
- [ ] #2 The Getting started card appears only after a successful empty fetch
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
