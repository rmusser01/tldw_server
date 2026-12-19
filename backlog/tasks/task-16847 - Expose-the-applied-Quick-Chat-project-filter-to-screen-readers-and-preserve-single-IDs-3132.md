---
id: TASK-16847
title: Expose the applied Quick Chat project filter to screen readers and preserve
  single IDs (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A single typed media ID produces neither the filter caption nor a restricted request. Link applied ID feedback to the field and keep it consistent with retrieval.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve a single typed ID in strict project requests alongside existing list formats and ignore invalid values.
- [x] #2 Describe the field with its applied filter only while that filter exists and verify in Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing strict project request options and accessible descriptions. bunx vitest run --maxWorkers=1 ChatSettings.test.tsx docs-rag-profile.test.ts useQuickChat. passed 48 tests in five files after two regression failures. Playwright Chrome mounted affected rows at 320/375/768/1024/1920px and verified the accessible description for 101, no reference for invalid or reset, list edits and no overflow. Shared UI lint, strict and scoped TS, strict ratchet, copy lint with five tests and git diff --check passed. No touched Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep a single positive ID when normalizing the project filter and link the input to its applied filter text.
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
