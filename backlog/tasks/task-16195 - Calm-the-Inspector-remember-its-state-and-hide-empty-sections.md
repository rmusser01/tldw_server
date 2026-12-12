---
id: TASK-16195
title: Calm the Inspector: remember its state and hide empty sections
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
R2-WRI-04 (P1).
- The Inspector opens on every note (about 320 px at 1440) and forgets that the user closed it (`useState(true)`).
- It shows "Reconcile now" with 0 tasks, an empty Sources box, and attachment-registry jargon.
- The default for new users is owner decision 4 (recommended: closed until the note has tasks, links or files). The rest is decision: none.

ADR check: ADR-142 Inspector; testids `notes-inspector-*` must stay.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Open/closed state persists across notes and reloads
- [ ] #2 Reconcile is hidden when the note has no tasks; empty Sources is hidden
- [ ] #3 Attachment copy is plain language when Sync storage is inactive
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
