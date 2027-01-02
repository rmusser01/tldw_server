---
id: TASK-16710
title: Preserve keyboard focus during Chat history confirmation (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve a keyboard user's position as confirmation actions disappear, become disabled or need another check.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep focus in history while checking a selection or confirming a review.
- [x] #2 Support retry, stale history, cancellation and completion without moving focus away from another control.
- [x] #3 Verify keyboard behavior in Chromium and regression tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Retain keyboard focus within the existing Chat history region as its confirmation actions change.
Chromium first reproduced focus falling to BODY at 320 px and three new tests failed. In apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 HistorySelectionReview.test.tsx useHistorySelection.test.tsx chat-notes-color-classes.guard.test.ts passed 354 tests in 3 files. Chrome via Playwright at 320 and 1440 px with the compiled review component and simulated controller verified focus on the history section during a check, retry focus, stale alert and keyboard refresh, and preserved focus in another field. Shared UI lint, strict TypeScript, scoped TypeScript, strict ratchet and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep keyboard focus on the history region during selection confirmation. Return to the available action when the result arrives and respect focus moved to the composer.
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
