---
id: TASK-16820
title: Use named Chat type roles for compact composers, workspace rails, persona and
  ingest status
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace remaining pixel font utilities in the Chat UI surfaces covered by #3132 N25 while preserving compact input sizes and readable status copy.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All three compact composer variants use the 13px control role, and desktop text remains unchanged.
- [x] #2 Workspace filters and badges, persona and ingest status use captions with the label role reserved for uppercase sections.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing shared type roles without changing design system policy. bunx vitest run --maxWorkers=2 src/components/Chat/composer/__tests__ InspectorRail.test WorkspaceRail.test ContextStagingCard BuddyShellDock. chat-notes-color-classes.guard sidepanel-chat.narrow-layout.contract passed 643 tests across 42 files. Shared hooks, strict TS, strict ratchet, scoped tsc and diff checks passed. Bandit found no Python in touched UI paths. Playwright with each client CSS at 320, 390 and 1280px confirmed 11/12/13/14px roles and long ingest badge wrapping. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use named roles across compact composers, workspace rails, status badges and side panel ingest, keeping desktop input sizing and allowing the ingest row to wrap.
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
