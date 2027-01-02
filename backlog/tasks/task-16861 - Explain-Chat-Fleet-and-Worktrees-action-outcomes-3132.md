---
id: TASK-16861
title: Explain Chat Fleet and Worktrees action outcomes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve unsent instructions and announce action outcomes in the Chat workbench.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Protect drafts and handle steering, cancellation, preview, apply and discard failures with accessible recovery.
- [x] #2 Distinguish accepted writes from refresh failures and guard duplicate actions and stale results.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing request recovery and workbench store contracts. bunx vitest run --maxWorkers=2 Workbench agent-workbench BrowserExecutionHostClient server-error-message.test.ts chat-notes-color-classes.guard.test.ts passed 83 tests. Playwright Chrome at 320/375/768/1024/1920 with controlled responses and seeded store verified keyboard retry, draft retention, partial success and no page overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep instructions until accepted, explain Fleet and Worktrees failures and preserve confirmed results when refresh fails.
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
