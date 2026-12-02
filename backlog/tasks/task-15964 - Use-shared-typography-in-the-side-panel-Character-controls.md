---
id: TASK-15964
title: Use shared typography in the side panel Character controls
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4105
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying shared type roles to the side panel Character controls guidance and session list.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Character controls section labels, guidance, session titles, status, metadata and page number follow the shared type scale.
- [x] #2 Long names and session references remain readable in a narrow sheet and session pagination remains usable with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. This migration reuses the shared type roles within one sheet. No new ADR is needed.
Verification on remote dev fe964be96f. Three typography assertions failed on the original sheet, and the original pagination overflowed at 240 px. All 28 focused Vitest tests, 48 Chromium layout cases, WebUI typecheck, extension compile, and scoped ESLint passed. The Chromium fixture used both client styles at 240, 320, and 768 px with default and enlarged type. The composer fixture logged its i18next and IndexedDB environment warnings while passing. Bandit found zero Python lines. Shared UI typechecking and the product-state guard match the 12 diagnostics and 27 findings on dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared type roles to the side panel Character controls guidance, labels, session titles, and metadata. Long text can wrap and the pagination controls reflow at narrow widths.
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
