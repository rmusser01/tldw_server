---
id: TASK-15970
title: Use shared typography in Character Chat session cards
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4181
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying shared type roles to Character Chat session cards in the Chat context rail.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Session titles, metadata, and Current or Resume labels use shared type roles.
- [x] #2 Long titles, character names, topics, and action labels stay readable at narrow widths with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The change applies existing type roles and wrapping within the existing Character Chat session list.
Verification. The session-title assertion failed on the previous type role. Chromium reproduced clipping in 64 of 96 baseline cases. The final layout passed all 96 cases at 200, 240, 280, and 320 px with default and enlarged text in light and dark themes using both client styles. The five focused Vitest files passed 112 tests. WebUI typecheck, extension compile, and scoped ESLint passed. Shared UI typecheck and the product-state guard matched the 12 existing diagnostics and 27 existing baseline exceptions on dev. Bandit found no Python files in the touched scope. No documentation changes were needed.
Opened draft PR #4181 against dev. The publish check passed 112 focused Vitest tests and 96 Chromium layout cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Session cards use shared body and caption roles. Long session titles, character names, and topics wrap so sessions stay distinguishable. Current and Resume controls can move to a second row at narrow widths.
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
