---
id: TASK-16194
title: Honour notes-new-1 and note= over draft and last-note restore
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
R2-WRI-07 (P1, raised from P2 in Phase 2).
- After a reload, `/notes?new=1` opened the previous session's last note and appended new typing to it (`ux-audit/notes-round2/out/p09.json` runs 2 and 4).
- After leaving a dirty draft, `?note=<id>` opened the recovered draft instead of the requested note.
- Untitled saved notes show "Note <uuid>" as the heading.

ADR check: ADR-142 route contract (`?note=`, `?new=1`); no ADR change expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An explicit ?new=1 always yields a blank draft, even after a reload with a previous session
- [ ] #2 An explicit ?note=<id> opens that note; a recovered draft is offered, not substituted
- [ ] #3 Untitled saved notes show "Untitled note"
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
