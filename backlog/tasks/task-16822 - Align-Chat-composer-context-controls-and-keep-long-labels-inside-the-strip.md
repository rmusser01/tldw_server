---
id: TASK-16822
title: Align Chat composer context controls and keep long labels inside the strip
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply #3132 N25 composer toolbar sizing to context actions, preserving independent remove controls and wrapping long values on narrow screens.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Action and dismiss targets use existing 32px desktop and 44px narrow or touch toolbar roles.
- [x] #2 Long labels and values wrap without clipping the dismiss action or changing independent keyboard activation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing toolbar size decision. bunx vitest run --maxWorkers=2 ComposerToolbar.test Playground.responsive-parity.guard composer-toolbar-tokens chat-notes-color-classes.guard passed 51 tests across 3 files. Shared hooks, strict TS, ratchet, scoped tsc and diff checks passed. Bandit found no Python in Playground. Playwright mounted the actual toolbar with both client styles at 320, 390, 900 and 1280px. Long content fit, Enter and Tab then Space invoked separate actions, and touch targets measured 44px even at 900px. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared toolbar targets for context controls and let labels and values wrap without displacing the remove action.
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
