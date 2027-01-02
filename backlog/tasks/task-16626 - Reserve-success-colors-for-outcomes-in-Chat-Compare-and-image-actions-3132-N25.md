---
id: TASK-16626
title: Reserve success colors for outcomes in Chat Compare and image actions (#3132
  N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Choose as answer and Keep active are actions, yet they use the same success color as confirmed outcomes. Apply the shared primary treatment, retain chosen semantics and preserve the destructive controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use primary action tokens and accessible focus states on choice and retention buttons, leaving success and destructive feedback distinct.
- [x] #2 Check rendered selection states, keyboard focus, contrast and responsive behavior in light and dark themes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the current primary and focus tokens without changing behavior. Two initial tests failed on the previous green classes. bunx vitest run --maxWorkers=2 PlaygroundCompareCluster PlaygroundChat.winner-copy PlaygroundChat.compare Message.error-recovery Message.heading-offset antd-theme.accessibility chat-notes-color-classes.guard.test.ts passed 344 tests across 8 files. Chromium Playwright with mocked API and synthetic Chat fixture at 1440, 390 and 320 px in light and dark themes passed 18 button checks including selection and deselection via Enter, viewport bounds, minimum text contrast 4.55:1 and focus contrast 4.47:1. Shared lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 tests and git diff checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use primary styles for Choose as answer, Chosen and Keep active. Retain pressed states and distinguish these choices from success and deletion feedback.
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
