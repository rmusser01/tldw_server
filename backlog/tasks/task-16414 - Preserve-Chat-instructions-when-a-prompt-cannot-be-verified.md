---
id: TASK-16414
title: Preserve Chat instructions when a prompt cannot be verified
status: In Progress
labels:
- chat
- bug
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After #4729, a failed library read can clear the active selection and a server edit between preview and save can replace the reviewed instructions. Guard all local writes before applying the selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed read leaves the selected library prompt, typed text and template unchanged.
- [x] #2 A changed or removed server system prompt cannot be copied or selected without a new preview.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced both failures on dev d70232eee0. No new ADR is required. The fix preserves existing prompt ownership and selection semantics without changing storage or API contracts.
Four checks failed before the repair on 028c7e2b21, including the three save regressions. All 38 tests passed in four Instructions suites after the change. ESLint passed and the project TypeScript compiler found zero diagnostics in the five edited source and test files. Checked English strings in both clients. No Python changes for Bandit. No setup or API changes. Used jsdom, no live server. Awaiting merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Block writes when the selected prompt read failed or when freshly fetched system text differs from the reviewed selection. Keep the draft open and explain how to reload the prompt without displaying raw storage errors.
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
