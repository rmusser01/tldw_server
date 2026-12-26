---
id: TASK-16983
title: Give the /notes list room and add resume cues (RocketNotes round 3, stage 3)
status: Done
labels:
- notes
- ux
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 3 of Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md (spec: Docs/Design/2026-12-19-notes-ux-review-rocketnotes.md). Fixes RN-NAV-01 and RN-HOME-01, and the owner's decision on resume cues in the empty draft: 'yes'. ADR required: no (ADR-142 zero-click blank draft with focus in the body is kept).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Import, Sync folder and Export live in a sidebar 'Notes actions' menu; row checkboxes are quiet until hover, focus or selection; the list footer fits without a size changer (RN-NAV-01)
- [x] #2 Sort, saved filters, filters and page size sit in one 'Filter and sort' panel, closed by default, with active filters still visible; at 1440x900 at least 12 note rows fit in the list (RN-NAV-01)
- [x] #3 A blank draft offers 'Continue <last note>' and overdue/due-today task counts without taking focus from the body, and the cues disappear once typing starts (RN-HOME-01)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stage 3 code complete at 46673449af8: T10 actions menu (+ accurate 'Export matching notes…' copy, Ruling 16), T11 Filter & sort panel (2 test fix rounds so tests open the panel before using its controls), T12 resume cues (fix round: 44 px touch targets, ISO due-date guard), and T1-R, a repair of 8 Notes tests Task 1's useMediaQuery call broke (found during T10 review; full-scope baseline diff confirmed nothing else regressed). Gates on 46673449af8: copy lint exit 0, shared-UI ESLint exit 0, import-cycle ratchet exit 0. Bandit: not applicable (frontend TypeScript only). Known skips: AC #2's live measurement (>=12 rows at 1440x900, no clipping at 1024x768) and the visual checks (footer fit, hover fade of row checkboxes, resume-cue placement, real-browser focus on /notes open) run in the plan's Task 16 live UAT; AC #2 and Done wait for that.
Renumbered from TASK-16929, which collided with open PRs; this branch's commit subjects were reworded to TASK-16983.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Stage 3 (RN-NAV-01, RN-HOME-01) shipped. The sidebar's import, sync and export actions moved into the header menu; sort, saved filters, filters and page size share one Filter & sort panel with active filters summarised; row checkboxes stay quiet until selection mode; the blank draft shows resume cues (last note, overdue tasks, Open tasks) that never cover the placeholder and vanish at the first keystroke. Live UAT on 2026-12-21 at 1440x900 with a 645-note DB: 13 rows fully visible (12 with Recent notes showing), up from 6 on dev; cues show 0 px overlap at 320-1440 px. Follow-ups (touch open-button height, F3 stacked Ask) are in TASK-16986.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
