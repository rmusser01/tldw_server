---
id: TASK-15963
title: Use shared typography in the side panel Conversation context popover
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4102
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying shared type roles to the side panel Chat Conversation context trigger and popover.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Context title, section titles, status and asset counts, preview, source tags, and feedback use the shared type scale.
- [x] #2 Long count and preview text stay readable in narrow panels, and existing context selection and readiness controls remain usable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. The migration reuses the existing shared type roles for one component. No new ADR is needed.
Verification on remote dev fe964be96f. Three typography assertions failed against the original component. All 36 focused Vitest tests, 48 Chromium layout cases for both client styles at 240, 320, and 768 px, WebUI typecheck, extension compile, and scoped ESLint passed. The Chromium fixture covered populated, empty, loading, and failed states with default and enlarged type. Bandit found zero Python lines in the touched scope. The shared UI typecheck and product-state guard match the 12 diagnostics and 27 findings on dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared body, caption, and label roles to the side panel Conversation context trigger and popover. Titles and counts can reflow, and long preview text wraps in narrow panels.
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
