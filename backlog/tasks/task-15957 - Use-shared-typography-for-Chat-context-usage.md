---
id: TASK-15957
title: Use shared typography for Chat context usage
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
Continue N25 in GitHub #3132 by applying the shared caption role to the Chat token meter and context footprint panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Compact, full, and unknown-window token readings use shared caption sizes. The context footprint rows, warning, and actions use the same role.
- [x] #2 Readings and actions fit at narrow panel widths when the caption size increases. Context configuration and contributor actions remain covered.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing caption role covers this presentation change.
Based on remote dev at c67eebfaaf. Four regression assertions failed before the fixed font sizes were migrated. All 27 focused tests in six suites passed. Chromium verified 112 cases covering both client styles, default and enlarged caption text, widths from 224 to 608 px, six meter variants, and the context footprint panel. WebUI typechecking, extension compilation, and diff checks passed. Scoped lint, shared UI typechecking, and the product-state guard matched dev diagnostics. Bandit found zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4082
Rebased #4082 onto b517cdabd3. Kept the current hover background on all five controls and inherited the caption size from the panel. All 10 context footprint and token progress tests passed. ESLint reported four warnings and no errors. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared caption role to compact, full, and unknown-window token readings and the context footprint panel. The rows, warning, and actions scale together at narrow widths.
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
