---
id: TASK-16727
title: Keep keyboard focus on desktop Chat panel controls (#3132 S6 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Inline Chat panels drop focus on toggle. When both panels close, the last edge control is removed as well. Use the shared control radius and avoid references to absent panels.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening and closing inline and overlay panels transfers focus to the corresponding control.
- [x] #2 Closing the last panel without a restore action returns focus to Chat. Never reference an absent panel.
- [x] #3 Verify keyboard behavior and themed control corners at multiple widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing shell focus behavior and theme radius to inline panels without changing preference storage.
Chrome fixture initially lost focus to body at 1280px and four regression cases failed. Corrected two earlier assertions expecting references to unmounted panels. Vitest run --maxWorkers=1 Playground.cockpit-rail-width.test.tsx Playground.cockpit-rail-restore.test.tsx Playground.cockpit-shell.test.tsx Playground.cockpit-short-viewport.test.tsx Playground.cockpit-a11y.test.tsx playground-cockpit-rail-layout.test.ts chat-notes-color-classes.guard.test.ts passed 146 tests. Chrome Playwright with the real shell and generated Tailwind CSS at 790, 950 and 1280px available width passed keyboard open/close, final focus and default radius checks. Scoped UI and frontend strict tsc passed, shared hooks lint 7030 files and strict TS ratchet 34 files passed. No Python changes for Bandit. Native screen-reader listening untested.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Move focus between desktop panel buttons and the Chat region when both panels close. Avoid stale focus after delayed preference changes, remove dangling control references and use themed corners.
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
