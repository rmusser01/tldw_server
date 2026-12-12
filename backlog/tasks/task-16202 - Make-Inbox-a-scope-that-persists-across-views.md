---
id: TASK-16202
title: Make Inbox a scope that persists across views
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
R2-ORG-01 (P2, M). Inbox is a view: picking Timeline, Collection or Graph drops the Inbox filter, so "my inbox on a timeline" can't be expressed.
Fix: an Inbox scope beside Notes/Trash that keeps the captured-note filter across List/Timeline/Graph. Touches the list query (`useNotesListManagement` keyword tokens), `?view=inbox` deep links and persisted view state, and the Graph query.
Also carries the R2-ORG-02 remainder: move saved filters into the tag filter's menu, and stop the NO-01 "More filters below" cue from covering the row at the scroll edge (its button is a tested NO-01 contract).

ADR check: ADR-142 consequence 1 (Scopes/Views); no ADR change expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Inbox sits in the Scope group and stays on when switching List/Timeline/Graph
- [ ] #2 `?view=inbox` links keep working
- [ ] #3 The cue no longer covers a control at 1024-1440 px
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
