---
id: TASK-15960
title: Use shared typography for Chat Compare result controls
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
Continue N25 in GitHub #3132 by applying the shared type scale to the Compare result header, model filters, preview toggles, and bulk split action.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The result heading, counts, filters, preview and diff actions, and bulk split control use shared caption typography. The uppercase Filter models label uses the shared label role.
- [x] #2 The controls fit narrow layouts with enlarged type and continue to filter replies, switch previews, and expose existing split actions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No ADR is required because the Compare result controls reuse the existing type scale.
Based on remote dev at 890c7a59aa. The integration test failed on the fixed Filter models size before the migration. All 34 focused tests across six suites passed. Chromium verified 48 cases covering both client styles, widths from 224 to 608 px, default and enlarged type, and active, filtered, and chosen states. Long model chips truncate inside their controls and the heading row wraps the alternatives action at narrow widths. WebUI typechecking, extension compilation, and diff checks passed. Scoped lint, shared UI typechecking, and the product-state guard matched dev diagnostics. Bandit found zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4091
Rebased #4091 onto b517cdabd3. Preserved mobile spacing and enabled wrapping. With the test renderer and virtualizer sharing React, the fork test failed because the query mock returned an empty list even for native fork capabilities. Updated the fixture to match ADR-050, verified the unsupported path separately and asserted the capability passed alongside the existing model and cluster boundary. No production fork logic changed. All 30 tests in seven suites passed. Shared ESLint reported 23 warnings and no errors. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared captions to the result heading, counts, filters, preview toggles, and bulk split action. Used the shared label for Filter models and kept long chips and alternatives actions inside narrow panels.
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
