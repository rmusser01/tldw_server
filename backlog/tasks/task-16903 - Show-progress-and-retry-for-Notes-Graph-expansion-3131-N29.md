---
id: TASK-16903
title: Show progress and retry for Notes Graph expansion (#3131 N29)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Connect the graph expansion control to the actual cursor request so a failed page can be retried without losing the loaded graph.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce pending expansion and disable repeated requests while the current cursor is loading.
- [x] #2 Keep loaded data on a transient failure, provide a retry using Expand graph and clear stale feedback on navigation.
- [x] #3 Verify request scope, success, failure and retry with tests and Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing cursor commands and graph limits without changing server contracts.
Four regression cases failed initially for missing pending status, scope feedback, error handling and retry guidance. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 useNotesGraphWorkspace.test NotesGraphWorkspace.nl11.list-pick-filters passed all 48 tests. Playwright Chromium using a local graph fixture confirmed a disabled Expand button and loading notice during a delayed page, two retained items after failure, then three items after retry with exactly two cursor requests. Extension compile, task ID and four task format checks passed. No Python changes for Bandit. Existing server limits remain in effect.
Shared UI lint, strict TypeScript and ratchet, full WebUI typecheck and end-of-file-fixer passed.
Renumbered #5907 to avoid the existing Watchlists parent and its subtasks in #5906. Rechecked the current expansion query key, retry cursor and stale authority guard.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Track pending cursor requests on the active graph, announce loading, and offer retry through Expand graph after a failed page without losing the current graph.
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
