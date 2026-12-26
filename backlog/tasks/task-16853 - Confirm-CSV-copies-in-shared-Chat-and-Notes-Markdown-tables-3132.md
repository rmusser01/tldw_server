---
id: TASK-16853
title: Confirm CSV copies in shared Chat and Notes Markdown tables (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TableBlock changes its icon before a clipboard write settles. Use the shared result status and leave CSV export available in Chat and Notes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce success only after a completed CSV write, give recovery for denied or unsupported writes and ignore stale feedback after table replacement.
- [x] #2 Keep CSV escaping, keyboard focus and narrow table and toolbar layout intact.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared copy feedback hook and status. Four new tests failed before implementation. bunx vitest run --maxWorkers=2 components/Knowledge/ Common/__tests__/Markdown Common/__tests__/TableBlock useCopyFeedback.test.tsx copy-feedback.test.tsx passed 209 tests. Playwright Chrome with controlled clipboard writes in Chat Markdown and Notes document preview at 320/375/768/1024/1920 passed pending, success, keyboard focus, refusal, download, stacking and width assertions. Copy lint and 5 tests, strict and scoped TypeScript, strict ratchet, shared hooks and diff checks passed. No Python changes or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Table copies wait for clipboard confirmation and point to Download CSV on failure. Replacing the table clears stale feedback.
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
