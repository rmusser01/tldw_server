---
id: TASK-16196
title: Give the canvas room at 1024 px: drop the standalone shortcuts row
status: In Progress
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
- [x] #1 The standalone Keyboard shortcuts row is gone; shortcuts stay reachable via ? and the help modal
- [ ] #2 At 1024x768 Edit, the canvas is at least 40% of the viewport height
- [ ] #3 The header fits in 2 rows at 1024
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Part 1 (shortcuts row and toolbar):
- The Keyboard shortcuts button is icon-only on the title row. It keeps its name, tooltip and test id, and `?` still opens the modal.
- The visible "Formatting" and "Assist" labels are gone; the toolbar keeps its `aria-label`.
- Summarize, Expand outline and Suggest tags are one antd "Assist ▾" menu. Its items keep their `notes-assist-*` test ids, and the trigger shows a spinner while an action runs.
- The divider before Assist is removed and the input-mode group margin went from `mr-2` to `mr-1`. Measured at 1024 the row needed 522 px of 512 (`out/p02g.json`); it now fits.
- Tests:
  - New stage20 test (icon on the title row) and stage10 test (one Assist menu). Both red first.
  - stage10 assist tests open the menu first.
  - The stage40 XP-15 test no longer checks the two removed labels.
- Live (`out/p02h-*.json`):

  | Viewport, view | Before (`p02`) | After |
  | --- | --- | --- |
  | 1024 Edit | 280 px (36.5%) | 295 px (38.4%); editor top 418 → 358, the footer no longer overflows |
  | 1024 Split | 220 px | 265 px |
  | 1440 Edit | 399 px | 459 px (51%) |

- Remaining for AC #2 and #3: at 1024 the header actions block is 353 px wide and wraps to two rows. Planned: the TSK-06 Study menu, plus Save & new into ⋯ below 1280 px.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
