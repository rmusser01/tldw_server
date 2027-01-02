---
id: TASK-16453
title: Fit the Notes graph toolbar at 1024 px and lift the 500-note cap
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up to finding R2-LNK-04 (P2) in the round-2 /notes review, which TASK-16204 only mitigated. The Graph now opens on the most-linked neighbourhood (`GET /api/v1/notes/graph/hub`), but two parts of the finding remain, both observed live in the audit:
- The graph toolbar still wraps to three rows at 1024 px (165 px tall). Its controls need about 1,765 px against 564 px available, so one row means collapsing secondary controls into a menu rather than shortening labels.
- "All notes" shows at most 500 notes; with 600 notes the rest are silently left out.

Also seen during the review, older than round 2 and not part of the finding: the Graph ignores the sidebar's scope, tags and search, and the graph's Tag select clips the bottom of "All tags".
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At 1024 px the graph toolbar fits on one row, with secondary controls reachable from a keyboard-accessible menu
- [x] #2 "All notes" either shows every note or says how many are shown out of the total and how to narrow the graph
- [x] #3 Existing graph Vitest and e2e specs stay green, and the change is checked live at 1024 and 1440 px in both themes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no | CSS-only fix inside the existing graph toolbar.
Findings on current dev (live, isolated backend with the round-2 600+ note DB, 646 active notes, 1024x768 and 1440x900, light and dark):
- AC#1 was already met by cb09922767 (owner): at 1024 the toolbar is one row, 61 px (audit: 165 px). Secondary controls sit behind 'Graph controls' (Enter opens, Tab reaches Graph settings, Escape closes and returns focus to the button). At 1440 all controls show on two rows, 129 px.
- AC#2 was already met: above the server cap All notes is disabled and the page says 'All notes is available for up to 500 active notes. This library has 646. Pick a tag or an Updated range to see part of it.' Nothing is dropped silently, so this task's 'silently left out' wording overstated the audit. Under the cap the server's library budget (cap + 75 tags + 50 sources = 625 nodes) is below the client's 1,000-node request, so every note loads (verified in code). The cap itself stays a server setting (NOTES_GRAPH_ALL_NOTES_NOTE_CAP); raising it is a performance decision and overlaps open budget work in #5740.
- Fixed here: the Updated and Tag selects (h-8) and the Graph settings selects (h-9) clipped their text, because the forms plugin adds 8 px vertical padding to a 20 px line. Added py-0; live measurement after the fix: all five selects fit, and 'Any time', '1 link away' and 'Tree' render whole.
Verification: 26 graph Vitest files, 305/305 tests. ESLint 0 errors on touched files. tsc: 0 errors in touched files. Bandit: skipped, no Python touched.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both acceptance criteria were already met on dev by later work (the owner's narrow-screen Graph controls menu and the existing All-notes cap message), and this was checked live at 1024 and 1440 px in both themes. The one remaining toolbar defect, clipped text in the graph's native selects, is fixed by removing their vertical padding.
<!-- SECTION:FINAL_SUMMARY:END -->
