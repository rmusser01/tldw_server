---
id: TASK-16206
title: Bring the Notes Dock to parity for conflicts and wikilinks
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
R2-XS-02 (P2, M). Dock and /notes disagree: a 409 is a toast in the dock vs a diff bar in /notes; no wikilink autocomplete in the dock; "Keywords (comma-separated)" vs "Tags"; "Note title..." vs "Title"; "Untitled Note" vs "Untitled"; the dock is not zero-click; underscore locale keys (`option:notesSearch_taskIncompleteReconciliationWarning`) can never resolve.

ADR check: none expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The dock shows conflicts and wikilink suggestions the way /notes does
- [ ] #2 Labels match /notes, and the underscore locale keys resolve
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
