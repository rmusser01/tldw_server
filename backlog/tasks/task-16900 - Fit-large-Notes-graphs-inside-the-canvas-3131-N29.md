---
id: TASK-16900
title: Fit large Notes graphs inside the canvas (#3131 N29)
status: Done
labels:
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow the initial overview and Fit action to include every loaded node even when 0.2x clips the graph.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fit oversized graphs on load and on demand without losing selection.
- [x] #2 Keep ordinary graph zoom limits and avoid zooming in when pressing Zoom out.
- [x] #3 Verify with canvas tests and Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This adjusts viewport bounds on the existing Cytoscape canvas.
The regression initially measured 0.2 instead of 0.08. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 NotesGraphCanvas.graph-view NotesManagerPage.stage21.accessibility-modal-focus NotesManagerPage.stage22.accessibility-regression passed all 31 tests. Both Browse tags lookups initially timed out loading the lazy host, including in isolation. Warmed NotesManagerOverlays as in stage 20 without changing assertions. Playwright Chromium on a 1440x760 local fixture measured 48/48 complete nodes at 0.11966x initially and after Fit, 36 after two zoom steps, unchanged selection and unchanged overview on Zoom out. Shared lint, strict TS and ratchet, extension compile, backlog ID and four format checks passed. No Python changes for Bandit.
WebUI bun run typecheck --incremental false and end-of-file-fixer passed.
TASK-16895 belongs to the earlier Persona Live validation in PR #5900. Renumbered this Notes graph task after verifying the duplicate on their combined tree.
PR #5901 compatibility check. The current head conflicts with #5899 at the initial fit and zoom test double, and with #5903 beside the layout option. Keep Fit independent of labels and layout, then verify both merge results and browser behavior. ADR-142 still governs the Notes workspace. No new ADR is needed for viewport handling.
Verified #5901 against dev, #5899 and #5903 with git merge-tree. All three merge together after separating the zoom floor updates from the layout and zoom listener. All 31 focused canvas and accessibility tests passed across reruns. The graph focus test and the graph accessibility scan each exceeded 15 seconds twice on a busy host. Only those two tests now allow 30 seconds. The scan checks controls within the graph and kept every axe rule. The stage 21 mock uses the typed stage 22 pattern. The merged graph suite passed 32 tests. Isolated Chromium showed all 48 nodes at 0.134x on load and Fit, retained selection, and a 0.2x floor for ordinary graphs. Chromium also verified the merged tag layout and 1.4x labels. No Python changed.
Further validation of the graph test with #5893 left the search role lookup unchanged and narrowed the button lookups. The Notes shell scan exceeded 15 seconds on three busy runs (18.2, 40.3, 28.4 seconds), passing in 10.5 seconds on others. The keyword picker took up to 19.3 seconds. Both timed out even without changes to their assertions. Follow the full-page and modal axe scan limits used in Dictionaries and WorldBooks. Keep the accessibility rules and checks intact.
All four stage 22 tests passed on the revised file. The shell scan uses 60 seconds and the picker and graph scans use 30 seconds. The graph focus check allows 30 seconds. Other test timeouts, the global limit and all axe rules remain unchanged. Verified with ESLint, Bandit (no Python files), git diff --check and backlog format checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fit oversized graphs on load and on demand, keeping the selected note and the normal zoom floor for smaller graphs. The viewport change merges independently with #5899 and #5903.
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
