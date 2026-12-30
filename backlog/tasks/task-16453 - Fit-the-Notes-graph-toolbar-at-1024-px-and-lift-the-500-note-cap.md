---
id: TASK-16453
title: Fit the Notes graph toolbar at 1024 px and lift the 500-note cap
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
Follow-up to finding R2-LNK-04 (P2) in the round-2 /notes review, which TASK-16204 only mitigated. The Graph now opens on the most-linked neighbourhood (`GET /api/v1/notes/graph/hub`), but two parts of the finding remain, both observed live in the audit:
- The graph toolbar still wraps to three rows at 1024 px (165 px tall). Its controls need about 1,765 px against 564 px available, so one row means collapsing secondary controls into a menu rather than shortening labels.
- "All notes" shows at most 500 notes; with 600 notes the rest are silently left out.

Also seen during the review, older than round 2 and not part of the finding: the Graph ignores the sidebar's scope, tags and search, and the graph's Tag select clips the bottom of "All tags".
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 At 1024 px the graph toolbar fits on one row, with secondary controls reachable from a keyboard-accessible menu
- [ ] #2 "All notes" either shows every note or says how many are shown out of the total and how to narrow the graph
- [ ] #3 Existing graph Vitest and e2e specs stay green, and the change is checked live at 1024 and 1440 px in both themes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
