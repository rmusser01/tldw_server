---
id: TASK-16602
title: Check concatenated Chat and Notes utilities and correct composer icon targets
  (#3132)
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared composer button hides its 24px compact size and small corners behind a string addition that the drift scanner cannot follow. Preserve complete class boundaries in plus expressions and verify the shared controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Guard reads complete Tailwind utilities across string concatenation with source locations and no invented tokens across dynamic holes.
- [x] #2 Fix newly exposed drift and verify compact and desktop composer controls in both clients, including coarse pointers.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing shared scale guard. Three red tests showed the ignored concatenation and legacy button sizes. Scanning exposed four off-scale utilities. bunx vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts drift-rules.test.ts drift-cli.test.ts drift-report.test.ts drift-tokens.test.ts src/components/Chat/composer/__tests__ ComposerToolbar PlaygroundToolsPopover usePopoverDialog passed 862 tests across 43 files after the independent TASK-16603 test correction. Copy lint and 7 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint and diff checks passed. node scripts/verify-design-system-drift.mjs --output /private/tmp/work602/report.json completed with advisory findings. Chrome node /private/tmp/work602/browser.cjs passed 10 cases across both client styles and 320 to 1440 px with real Terminal Stack, Split Brief and Radial Command components using fixture data. Measured compact, desktop and coarse-pointer buttons, source and brief controls, keyboard activation, send clicks and page overflow. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Read static concatenated utilities with original source locations. Use 28 and 32px icon targets, 44px coarse pointer targets and 8px corners. Let Split Brief controls wrap.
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
