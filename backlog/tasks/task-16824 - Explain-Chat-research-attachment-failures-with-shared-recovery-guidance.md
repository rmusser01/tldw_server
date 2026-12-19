---
id: TASK-16824
title: Explain Chat research attachment failures with shared recovery guidance
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the #3132 Q14 formatter instead of surfacing raw bundle errors when Use in Chat fails.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Current failed research attachments report plain recovery guidance without exposing internal messages or codes.
- [x] #2 Stale failures stay silent and successful attachments still work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing shared request error formatter for one Chat action. bunx vitest run --maxWorkers=2 PlaygroundChat.research-action-freshness PlaygroundChat.research-status.integration server-error-message.test passed 73 tests. Copy lint and five tests, scoped ESLint against existing counts, strict TS, strict ratchet and scoped tsc passed. Bandit found no Python in Playground. Playwright notification fixture using the component error block at 320, 390 and 1280px verified 412 and 403 guidance without raw details or overflow. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain why attaching research results failed without displaying internal errors. Obsolete requests stay silent.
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
