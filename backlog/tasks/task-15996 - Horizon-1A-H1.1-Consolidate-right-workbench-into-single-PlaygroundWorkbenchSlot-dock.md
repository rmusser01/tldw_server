---
id: TASK-15996
title: 'Horizon 1A (H1.1): Consolidate right workbench into single PlaygroundWorkbenchSlot
  dock'
status: Done
labels:
- webui
- chat
- ux
dependencies:
- TASK-15990
- TASK-15995
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement PlaygroundWorkbenchSlot (Zone 4 single right dock with Inspect, Canvas, and Side-Chat tabs) per ADR-097 and Docs/Design/2026-12-04-chat-workbench-horizon-0-1-design.md. Replace dual side rails & floating side-edge restore tabs with slim Zone 2B dock bar triggers (Inspect Cmd+I, Canvas Cmd+., Side-Chat), closed by default, desktop width preference (360px / expanded 480px), 1024-1439px mutual exclusion with ChatSidebar (>= 520px center floor), and single-mount AntD Drawer below 1024px with native Escape and focus return.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PlaygroundWorkbenchSlot renders Inspect, Canvas, and Side-Chat inside a single mutually-exclusive Zone 4 right dock closed by default
- [x] #2 Zone 2B slim dock triggers open/toggle tabs via click and Cmd/Ctrl+I / Cmd/Ctrl+. shortcuts with 1024px sidebar mutual exclusion and <1024px AntD Drawer focus return
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented PlaygroundWorkbenchSlot (Zone 4 single mutually-exclusive right dock with Inspect, Canvas, and Side-Chat tabs), closed by default, desktop standard/wide width toggle, 1024-1439px mutual exclusion with ChatSidebar, and single-mount AntD Drawer below 1024px with native Escape and focus return. Wired Zone 2B dock triggers (Inspect Cmd/Ctrl+I, Canvas/Artifacts Cmd/Ctrl+., Side-Chat) in Playground.tsx and hid legacy edge restore tabs and mobile stacked rail bars when Zone 4 dock is active. Verified 7/7 Vitest suites (47/47 tests) including PlaygroundWorkbenchSlot.test.tsx and all cockpit guards. Bandit skipped (TypeScript only).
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
