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
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fit oversized Notes graphs at startup and on demand. Allow zooming out to the fitted scale while keeping the normal minimum for layouts that already fit.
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
