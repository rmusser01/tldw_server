---
id: TASK-16860
title: Report Chat workbench Terminal request outcomes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workbench presents failed terminal lists as empty, drops unsent input and does not catch failed create or close requests. Give accessible status and recovery without exposing server errors.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Distinguish loading, list failures with retry, disconnected, empty and ready. Confirm create and close only when complete, retaining the terminal after a rejected close.
- [x] #2 Scope drafts and feedback to the chosen terminal. Preserve unsent text, handle incomplete cleanup safely and prevent repeated pending actions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing shared request recovery and inline alert/status semantics. Five initial cases and a keyboard focus test failed before fixes. bunx vitest run --maxWorkers=2 Workbench agent-workbench BrowserExecutionHostClient server-error-message.test.ts chat-notes-color-classes.guard.test.ts passed 75 tests. Playwright Chrome at 320/375/768/1024/1920 used the connected panel and store with controlled API replies and a mock terminal host. Verified list retry, create and close failures and confirmations, focus return, unsent input, interrupt failures, no raw details and page width. No live terminal processes were used. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Terminal distinguishes a failed list from an empty workspace, preserves unsent drafts per terminal and reports create, close, interrupt and cleanup outcomes with recovery guidance.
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
