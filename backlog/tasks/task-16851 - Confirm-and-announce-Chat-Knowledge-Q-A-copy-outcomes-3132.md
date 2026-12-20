---
id: TASK-16851
title: Confirm and announce Chat Knowledge Q&A copy outcomes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Answer and source cards report success before clipboard completion and hide write failures. Use shared copy feedback and preserve the result association across sorting and replacement.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Wait for confirmation on both actions and expose accessible success or actionable failure without raw diagnostics.
- [x] #2 Keep exact original content, prevent stale results on replacement and verify pending, rejected, unsupported and successful writes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the shared clipboard writer, feedback hook and live status. bunx vitest run --maxWorkers=2 components/Knowledge/ useCopyFeedback.test.tsx clipboard.test.ts CodeCopyButton CompactMessage.test.tsx copy-feedback.test.tsx passed 106 tests across 20 files after four red regressions. Playwright Chrome mounted answer and chunk cards at 320/375/768/1024/1920px with controlled clipboard writes. Confirmed keyboard activation, pending and resolved status, refusal, unsupported clipboard, stale completion suppression and fit. Removed stale hooks suppression. Shared UI lint, strict and scoped TS, strict ratchet, copy lint plus five tests and diff checks passed. No touched Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Show and announce only confirmed Q&A copies. Keep failure hints available, preserve pending writes across sorting and ignore stale completions.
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
