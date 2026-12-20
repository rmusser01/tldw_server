---
id: TASK-16832
title: Share the Chat toolbar control scale with Notes Graph
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply #3132 N25 to Notes Graph buttons, switches, search, filters and settings. Preserve the existing one-row collapsed layout and keyboard access independently of TASK-16453's library scope work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat and Notes Graph share 13px toolbar labels, 8px corners and responsive 32px desktop and 44px touch heights.
- [x] #2 Graph view switches, controls, filters and settings remain operable by keyboard without overflowing the collapsed toolbar.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Shares the existing responsive toolbar scale across Notes and Chat, preserving IconButton defaults. bunx vitest run --maxWorkers=2 NotesGraph IconButton composer-toolbar-size-tokens chat-notes-color-classes.guard passed 308 tests. The wider suite caught a stale button query after search results became options. Verified the corrected selector still reveals and centres a filtered node. Chromium notes-graph-suggestions.spec.ts --grep 'keeps the graph toolbar' passed against a local Next server with the fixture and extended startup timeout. Mounted Chrome checks at 320, 1024 (touch and desktop), and 1440 verified sizes, tag field typography and Escape focus. Shared hooks, strict TS, ratchet, scoped tsc, e2e ESLint, copy lint plus five tests and diff checks passed. No Python in the touched paths.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share toolbar tokens between Chat and Notes Graph. Preserve touch targets and make select padding fit the desktop size while leaving room for the arrow.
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
