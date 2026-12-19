---
id: TASK-16831
title: Explain Chat retry refusals and retire stale saved question feedback
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 Q14 and N24 replace internal codes in Chat recovery details with plain guidance and keep async review state scoped to the current selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Retry details and saved-question errors explain account changes through shared copy without exposing internal codes.
- [x] #2 Changing the selection retires pending saved question reviews, retry errors and busy state.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing Chat retry translation and React view identity conventions. bunx vitest run --maxWorkers=2 HistorySelectionReview saved-question-retry server-error-message passed 240 tests after five red cases. Rechecked 143 HistorySelectionReview tests after supplying the missing instructionsSupported fixture field and checking dismissal of translated details. Shared hooks, strict TS, strict ratchet, scoped tsc, targeted ESLint (six existing warnings), diff, copy lint and five copy tests passed. Bandit found no Python in changed UI paths. Chrome Playwright mounted the review with simulated requests at 320 and 1024px, verifying account guidance and retirement of pending review and retry responses on session change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Translate recognized retry failures and keep prompts, pending controls and alerts with the selection that requested them.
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
