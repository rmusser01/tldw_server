---
id: TASK-16599
title: Connect the Chat workspace skip links to the open desktop workbench (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The optional panel follows the entire transcript. Provide keyboard shortcuts in tab order from the shared workspace frame to the open dock and back, without changing routes, persistent settings, drawer traps or opening a hidden panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Skip from the Chat workspace to the open desktop workbench and back to Chat with visible keyboard focus, preserving the address and current view.
- [x] #2 No dead links in closed, mobile and focus layouts. Verify real component transitions, controls and Escape.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses WorkspaceFrame and preserves the single optional right dock and mobile drawer established by ADR-151. Two initial tests failed on the absent workbench link. bunx vitest run --maxWorkers=2 PlaygroundWorkbenchSlot Playground.cockpit Playground.horizon0c-layout-a11y Playground.responsive-parity AgentWorkbenchZone4 NotesManagerPage.ax03 NotesManagerPage.stage23 NotesManagerPage.stage19 WorkspaceFrame Playground.transcript-log.integration chat-notes-color-classes.guard.test.ts passed 252 tests in 17 files including Notes skip navigation. Copy lint and 7 tests, locale parity, strict TS, strict ratchet, scoped UI TS, shared UI lint and diff checks passed. Chrome node /private/tmp/work599/browser.cjs passed 10 checks with the real shell and workbench around a 250-action transcript fixture using WebUI and extension styles at 320, 768, 1024, 1440 and 1920 px. Verified visible keyboard links, focus, URL retention, access to controls, Escape, reopening, Focus mode and mobile drawer exclusion. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Skip directly to the open desktop Chat workbench and back to Chat. Share link rendering with Notes and retain deferred focus for collapsed Notes targets.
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
