---
id: TASK-16204
title: Give the graph a sensible default focus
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
R2-LNK-04 (P2, M). At 600 notes the Graph opens on a single node, "All notes" is capped at 500, and the toolbar wraps to 3 rows. Fix: default to the most-linked neighbourhood; collapse the toolbar.

ADR check: none expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Graph opens on the most-linked neighbourhood, not a single node
- [ ] #2 The graph toolbar fits one row at 1024 px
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
