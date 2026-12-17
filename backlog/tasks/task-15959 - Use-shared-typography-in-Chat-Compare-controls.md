---
id: TASK-15959
title: Use shared typography in Chat Compare controls
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying the shared caption role to the Chat Compare toggle, selected models, and model picker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Compare controls, counts, visible model labels, and picker copy use the shared caption role.
- [x] #2 Long model labels and controls fit the composer at larger text sizes. Compare activation, model selection, and limits remain covered.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No ADR is required because the Compare controls use the existing shared type scale.
Based on remote dev at 890c7a59aa. Both typography assertions failed on the previous fixed sizes. All 13 focused tests in six suites passed. Chromium verified 80 cases covering both client styles, default and enlarged type, narrow and wide toolbars, and empty and full picker states. At 224 and 288 px the selected controls wrap and chip captions truncate within the picker trigger. At 608 px the controls fit on one row. WebUI typechecking, extension compilation, scoped ESLint, and diff checks passed. Shared UI typechecking and the product-state guard matched the dev diagnostics. Bandit found zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4090
Rebased #4090 onto b517cdabd3. Used the theme foreground on the selected count and preserved label wrapping. With the virtualizer and renderer sharing one React instance, seven tests in four suites passed. Shared ESLint passed without warnings. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared captions to the Compare toggle, counts, selected-model chips, and model picker copy. Allowed the selected controls to wrap and constrained chip label widths so the count and picker remain visible.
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
