---
id: TASK-15953
title: Use shared typography in Chat citations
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
Continue issue #3132 N25 with the shared WebUI and extension Chat citation panel. Use the existing type scale for citation rationale, pinned-source status, and source actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Citation explanations, pinned status, and source actions use the shared caption scale. The uppercase rationale heading uses the shared label token.
- [x] #2 Citation details and controls stay readable at a narrow side panel width and with enlarged type tokens.
- [x] #3 Existing citation actions continue to work and focused tests pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The change applies existing shared type tokens to the Chat citation panel. Docs/ADR/098-advisory-ui-design-drift-reporting.md describes advisory drift reporting.
Based on remote dev at 5dddf221ab. Both regression cases failed on fixed pixel sizes before implementation. All 266 focused tests in 14 suites passed after implementation. Chromium checked rendered citation cards and toolbar controls with WebUI and extension styles at 288 and 608 px content widths using default and enlarged caption and label tokens. WebUI typechecking, extension compilation, and git diff --check passed. Scoped ESLint, shared UI typechecking, and the product-state guard matched the dev baseline. Bandit found zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4064
Rebased #4064 onto f77d29e79b. Kept the verification reason, current revision and all three badge locations. The 32 tests in seven suites passed, including deleted, locked and drifted sources and citation actions. Shared ESLint reported 48 warnings and no errors. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared caption role to source excerpts, rationale details, pinned status, and citation actions. Used the shared label role for the Why this source heading. The source row wraps when it runs out of room so voting controls stay inside a narrow panel.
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
