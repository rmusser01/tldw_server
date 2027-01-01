---
id: TASK-16894
title: Show Notes Graph node labels at higher zoom (#3131 N29)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reveal node names when zooming into a busy graph without filling the overview with text.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show note and source names at high zoom on graphs with more than 40 nodes and hide them again when zooming out.
- [x] #2 Preserve small graph, tag, hover, selection, focus and edge label behavior.
- [x] #3 Verify with canvas tests and Chromium zoom controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing Cytoscape canvas and does not change data or layout contracts.
The threshold regression initially failed because zoom made no label changes. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 notes-graph-view.test NotesGraphWorkspace NotesGraphCanvas NotesGraphFilters passed 164 tests across 17 files. Playwright Chromium using a 48-note fixture at 1440x760 confirmed 1 named node at 0.2x, 48 at 1.78x with 3 in the viewport, and 1 after Fit. Selection count remained 1. At the existing minimum zoom Fit cannot bring every node of this wide fixture into view, including the selected note. Shared lint, strict TS and ratchet, WebUI typecheck, extension compile, task ID and four backlog format checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
On graphs over 40 nodes, reveal node names at 1.4x when the existing 10px text reaches 14px. Change the zoom class only on threshold crossings and preserve selection and hover styling.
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
