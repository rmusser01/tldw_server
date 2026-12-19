---
id: TASK-16855
title: Distinguish Chat Knowledge QA failures from empty results (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace raw server warnings and misleading empty search results with shared recovery copy. Keep usable sources when answer generation fails.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show accessible recovery for failed and partial searches without exposing server text or hiding valid results.
- [x] #2 Preserve timeout and no-match states, existing sources after failed answers, and clear stale failures on retry.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing request recovery classifier and inline alert pattern. Regression tests reproduced raw warning text, misleading empty results, rejected scope changes and lost sources before fixes. bunx vitest run --maxWorkers=2 components/Knowledge/ server-error-message.test.ts chat-notes-color-classes.guard.test.ts passed 139 tests. Playwright Chrome with the QA hook and view and controlled server responses at 320/375/768/1024/1920 passed authentication failure, keyboard retry, partial warning, rate-limited generation, retained sources, no leaked detail, no horizontal overflow and genuine empty results. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests and diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
QA search identifies failures and partial results with plain recovery guidance. Unsuccessful answer generation leaves retrieved sources and the retry action available.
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
