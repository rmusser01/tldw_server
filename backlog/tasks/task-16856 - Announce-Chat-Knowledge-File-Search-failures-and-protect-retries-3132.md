---
id: TASK-16856
title: Announce Chat Knowledge File Search failures and protect retries (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
File Search reports empty results on a rejected request. Share the QA warning and recovery pattern and keep superseded requests from updating current search feedback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Distinguish a failure from a timeout and no matches visually and for screen readers. Provide keyboard retry and safe recovery guidance.
- [x] #2 Clear the warning when retrying and ignore late responses or errors from older searches.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the shared request recovery classifier and reuses one inline warning across both search tabs. Five tests failed before the fix including late success and timeout overwriting newer results. bunx vitest run --maxWorkers=2 components/Knowledge/ server-error-message.test.ts chat-notes-color-classes.guard.test.ts passed 143 tests. Playwright Chrome with the File Search hook and tab using controlled server responses at 320/375/768/1024/1920 verified sign-in and scope errors, keyboard retry, timeouts, loading, visible and announced no matches, no duplicate no-results announcement on failure and width. Strict and scoped TypeScript, strict ratchet, shared hooks, copy lint and 5 tests, diff checks passed. No documentation or Python changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
File Search gives safe recovery instructions and keyboard retry without announcing false empty results. Older searches cannot clear new results or finish their loading state.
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
