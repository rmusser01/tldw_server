---
id: TASK-16416
title: Protect prompt selections in the Character and scene Instructions sheet
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Integrate #5055 with #4821 after the Stage 3 character UI changes. Preserve existing prompt selections on failed reads and reject changed server prompts without losing edits.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed prompt lookup cannot clear an existing selection.
- [x] #2 Save cannot accept unseen changes to a library prompt, including in a saved character chat.
- [x] #3 Character, scene and Instructions regression tests pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #4821. Review against the Stage 3 design in Docs/Design/plans/2026-12-11-chat-composer-tools-rows-stage-3.md. No new ADR required. This retains existing selection and saved-character behavior.
Four failures reproduced at d0c10fd52b. Ported the #5055 source-read and changed-preview checks while retaining the Stage 3 character labels and the saved character path that writes the reviewed text directly. All 726 tests in 25 extant changed UI suites passed. Shared UI ESLint passed. No Python changes for Bandit. No live provider or native extension testing.
After #5055 landed, reconciled the two overlapping Instructions edits with dev 5ae3cfce83. Retained the saved-character behavior and confirmed the resulting Playground tree is identical to 92fa630001. 775 tests passed in 27 suites, including the current model catalog and selector tests. ESLint and diff checks passed. No Python changes against the merge parent for Bandit. Integrated dev without rewriting the parent shared with #5048.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Instructions refuses to clear the selection on failed reads and leaves the sheet open for a changed server prompt. A saved character chat continues to use the typed text the user reviewed.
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
