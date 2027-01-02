---
id: TASK-16709
title: Clarify pending and changed Chat history selections (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Separate active confirmation from uncertain confirmation and tell users how to recover without internal history terms.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explain when to wait and when to check saved choices.
- [x] #2 Describe changed history in terms of messages and where to continue.
- [x] #3 Guard against internal history terms and verify rendered recovery actions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing history states, recovery controls and locale checks.
Red first for copy lint and two component assertions. From apps/packages/ui, node --test scripts/check-chat-notes-copy.test.mjs passed 18 tests. node scripts/check-chat-notes-copy.mjs origin/dev passed. ./node_modules/.bin/vitest run --maxWorkers=2 HistorySelectionReview.test.tsx useHistorySelection.test.tsx chat-notes-color-classes.guard.test.ts passed 351 tests in 3 files. Six English extension strings matched the primary catalog. Playwright in Chrome at 320 and 1440 px with a simulated controller verified saving status, no premature action, and keyboard activation of Check selection and Refresh history. Shared UI lint, strict TypeScript, strict ratchet, scoped TypeScript and diff checks passed. No Python for Bandit. No native screen reader session.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Separate saving from an unknown save result, explain where to continue after history changes and guard against internal selection terminology in primary copy.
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
