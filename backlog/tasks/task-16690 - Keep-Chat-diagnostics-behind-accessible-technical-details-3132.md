---
id: TASK-16690
title: Keep Chat diagnostics behind accessible technical details (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat actions append provider diagnostics to replies, clipboard and speech. Keep those actions plain and make technical details keyboard-readable across message renderers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reply and copy actions omit technical details for arbitrary errors and never fall back to encoded payloads with blank copy.
- [x] #2 Both full message renderers expose a shared expandable disclosure with keyboard-readable wrapped diagnostics.
- [x] #3 Verify error actions, disclosure behavior and frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing Chat copy and disclosure patterns without changing stored payloads. Regression tests reproduced a raw API path in reply previews and missing disclosure semantics. From apps/packages/ui, bunx vitest run --maxWorkers=2 chat-error-message.test Message.error-recovery Message.heading-offset useMessageState ChatErrorBubbleInView chat-notes-color-classes.guard passed 251 tests across six suites. Playwright Chromium using isolated ChatErrorDetails with both compiled client styles at 320px and 1280px verified Tab, Enter, PageDown, Shift+Tab, Space, wrapping and collapsed state. Shared hooks passed 7025 files, scoped and project TypeScript passed, strict ratchet passed 31 files. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use plain summary and hint for replies, copy and speech, with a localized fallback. Share a keyboard-accessible technical disclosure outside the live alert and reset it when diagnostics change.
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
