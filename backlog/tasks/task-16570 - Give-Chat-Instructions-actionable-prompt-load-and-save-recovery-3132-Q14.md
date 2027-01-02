---
id: TASK-16570
title: Give Chat Instructions actionable prompt load and save recovery (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat Instructions silently hides failed server prompt listings and uses generic messages for prompt read and save errors. Reuse request recovery without losing drafts or surfacing stale results.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report server listing and detail failures with shared localized guidance and a retry path. Keep unconfigured libraries quiet and ignore stale feedback.
- [x] #2 Route save errors through shared recovery while preserving specialized source messages and unsaved drafts. Verify with integration tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing ADR-065 API error type and shared request recovery under ADR-151. Red tests reproduced lost status and scope codes, silent failed listings, stale row errors, generic detail and save notices, and focus loss on retry. bunx vitest run --maxWorkers=2 InstructionsSheet InstructionsServerLibrary InstructionsImprove instructions-state PlaygroundInstructions server-prompt-library PromptSelect server-error-message.test useAntdNotification chat-notes-color-classes.guard.test.ts passed 245 tests in 13 files. Playwright Chrome at 320, 375, 768, 1024 and 1920 px verified list recovery, keyboard focus, failed and successful prompt selection, and a scope-change save failure with draft preserved. Used simulated API responses, no live backend. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat Instructions explains server prompt failures, offers a keyboard-accessible retry and ignores errors from superseded selections. Preserved specialized save notices and the unconfigured state.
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
