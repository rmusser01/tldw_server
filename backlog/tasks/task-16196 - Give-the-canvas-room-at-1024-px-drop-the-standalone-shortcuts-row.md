---
id: TASK-16196
title: Give the canvas room at 1024 px: drop the standalone shortcuts row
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
R2-WRI-02 (P1, M).
- At 1024×768 the editable canvas is 220 px in Split and 280 px in Edit (table 3a).
- "Keyboard shortcuts" takes a full row under the title, though `?` and the help modal exist.
- Assist wraps to its own row, and the header wraps to 3 rows.
- The S part is removing the shortcuts row. Header wrapping is the M part.

ADR check: ADR-142 consequence 2 (canvas).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The standalone Keyboard shortcuts row is gone; shortcuts stay reachable via ? and the help modal
- [ ] #2 At 1024x768 Edit, the canvas is at least 40% of the viewport height
- [ ] #3 The header fits in 2 rows at 1024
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
