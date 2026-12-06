---
id: TASK-15962
title: Use shared typography in the Chat Request preview
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4099
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying the shared type scale to the Chat Request preview in the context rail.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Request preview headings, entry labels, status badges, supporting copy, and disclosure text follow the shared type scale.
- [x] #2 The preview remains readable in a narrow rail with enlarged type and keeps its status, collapse, and details controls usable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. This component migration reuses the existing shared type roles. No new ADR is needed.
Verification on remote dev 890c7a59aa. The summary and details typography assertions failed against the original component. All 59 focused Vitest tests, 48 Chromium layout cases for both client styles at 172 to 296 px with default and enlarged type, WebUI typecheck, extension compile, and scoped ESLint passed. Bandit found zero Python lines in the touched scope. The shared UI typecheck and product-state guard match the 12 diagnostics and 27 findings on dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared body, caption, and label roles to the Chat Request preview. The header reflows long status copy and keeps the collapse and details controls usable in narrow rails.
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
