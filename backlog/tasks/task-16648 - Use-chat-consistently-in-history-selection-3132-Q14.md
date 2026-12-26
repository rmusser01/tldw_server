---
id: TASK-16648
title: Use chat consistently in history selection (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Align history selection controls and recovery text with the Chat glossary and catch regressions in copy lint.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use chat across English history selection labels, messages and fallbacks.
- [x] #2 Test the terminology gate and verify history controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing glossary without changing behavior or storage. node --test scripts/check-chat-notes-copy.test.mjs reproduced the missing diagnostic, then passed 12/12. node scripts/check-chat-notes-copy.mjs --all and origin/dev passed. 109 top-level English strings matched. bunx vitest run --maxWorkers=2 HistorySelectionReview.test usePlaygroundSessionPersistence.history-selection.test useHistorySelection.test Playground.history-controls.integration Playground.interrupted-replies.integration Playground.native-refusals.integration passed 410/410. HistorySelectionReview rerun 144/144. playwright test e2e/workflows/chat-history-selection.spec.ts --grep 'two mounted views' --project=chromium --workers=1 --retries=0 passed 1/1. Shared hooks, strict tsc, scoped tsc, strict ratchet and git diff --check passed. No Python changes for Bandit. Extension browser and real-server suites not run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Aligned history selection controls, recovery text and accessible names with the Chat glossary. Added copy lint for nested and dotted history selection strings.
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
