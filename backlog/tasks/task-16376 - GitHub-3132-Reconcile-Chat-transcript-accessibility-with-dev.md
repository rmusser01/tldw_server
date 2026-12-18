---
id: TASK-16376
title: 'GitHub #3132: Reconcile Chat transcript accessibility with dev'
status: Done
labels:
- frontend
- chat
- accessibility
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/3994
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Bring draft PR #3994 onto current dev. Keep accessible transcript navigation and scope-change copy alongside current edit permission feedback, the compaction summary, and provider-specific recovery guidance.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The draft merges cleanly against the dev commit used for this update.
- [x] #2 Keyboard navigation moves between transcript turns and skips the compaction summary, whose own controls remain usable.
- [x] #3 The merged Chat message retains edit availability feedback and transcript headings, and the error formatter retains both scope and provider recovery behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This reconciles existing Chat navigation, editing and error handling with the compaction behavior already in dev.
Resolved all three conflicts against dev 9c039f852a and verified that its successor 5dc32728de adds no frontend changes. Kept user-bubble edit gating, transcript headings, the compaction summary and dev provider guidance alongside the draft scope-change copy.
All 391 focused tests passed in 18 files. Two new regressions failed before correction and passed afterward. Chromium exercised native keyboard moves across the summary and legacy Compare row using production components. Scoped ESLint, copy lint and git diff --check passed. TypeScript reproduced the 32 dev diagnostics. There is no Python in the resulting PR diff.
Rebased #3994 onto dd0e3bb636. Renumbered from TASK-16157 because dev uses that ID for another task. The rebase matched the clean integration tree, including prior conflict resolutions. Verified all 283 tests in the 10 changed suites with one React instance, and scoped ESLint across 32 UI files. No Python code changed.
Rebased #3994 with the saved Chat files display. The turn heading precedes the attachment list and the user bubble retains its disabled reasons and saved originals. Restored the original merge resolution for visible-turn keyboard navigation and Compare results. The ten changed suites and the saved-files suite passed all 291 tests. Scoped ESLint passed across 32 UI files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Chat transcript draft incorporates current dev. Keyboard navigation follows visible turns and skips the compaction summary. The older Compare row remains reachable, and message editing, compaction controls and error recovery retain their behavior.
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
