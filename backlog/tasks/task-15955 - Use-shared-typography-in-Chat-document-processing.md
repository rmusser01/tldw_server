---
id: TASK-15955
title: Use shared typography in Chat document processing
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
Continue N25 in GitHub #3132 by applying shared type roles to document handling choices and transcript processing updates in WebUI and extension Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Document handling uses the shared uppercase label role. Choice descriptions, availability and processing status, per-file controls, and transcript recovery details use the shared caption role.
- [x] #2 Document handling controls and transcript details remain readable in a narrow panel with enlarged type. Existing processing transitions and live announcements remain covered.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing type scale in two Chat document-processing components.
Based on remote dev at c67eebfaaf. Both typography regression assertions failed on the previous fixed text sizes. All 81 focused tests in eight suites passed. Chromium verified 40 combinations of WebUI and extension styles, default and enlarged type, collapsed and expanded controls, and panel widths from 288 to 608 px. The narrow desktop layout exposed overflow in the fixed three-column grid. The updated grid reflows to one, two, or three columns and text fits inside each choice. WebUI typechecking, extension compilation, scoped ESLint, and diff checks passed. Shared UI typecheck and product-state diagnostics matched dev. Bandit found zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4075
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared caption role to document-handling controls, availability and processing status, and transcript recovery details. Applied the shared label to the Document handling heading and made the choice columns follow the available panel width.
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
