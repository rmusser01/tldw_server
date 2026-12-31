---
id: TASK-16893
title: Filter Notes Graph by minimum connections (#3131 N29)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Help readers find well-connected notes in the loaded graph without confusing multiple edges with distinct neighbors.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer keyboard-accessible minimum connection choices with Linked notes only.
- [x] #2 Count distinct other notes over enabled note links for higher thresholds. Retain focus, selection and valid edge endpoints.
- [x] #3 Keep the default linked and unlinked behavior and verify in tests and Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This extends the current client-side graph filter and uses existing edge data without changing server contracts.
Initially failed for the missing control and retained low-degree notes. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 notes-graph-view.test NotesGraphWorkspace NotesGraphFilters passed 145 tests across 16 files. Playwright Chromium at 1440x760 with three fixture notes verified typing 2 retained keyboard focus and the canvas described one item and zero links. Turning the filter off and back on restored 1. Shared lint, strict TS and ratchet, WebUI typecheck, extension compile, task ID and four backlog format checks passed. No Python changes for Bandit. Thresholds above one use loaded links only. Server degree includes tag and source memberships.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Add minimum connections to Linked notes only. Count distinct neighbors across enabled note links and preserve focused and selected nodes.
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
