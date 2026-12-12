---
id: TASK-16198
title: Explain an empty-body save in plain words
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
R2-WRI-11 (P2, new in Phase 2). A note with a title and an empty body is rejected, and the error bar shows the raw validation text "String should have at least 1 character".

ADR check: none. Server validation is unchanged unless the owner wants title-only notes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Saving a title-only note either succeeds or explains in plain words what to add
- [ ] #2 No raw Pydantic message reaches the UI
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
