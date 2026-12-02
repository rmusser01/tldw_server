---
id: TASK-15965
title: Use shared typography in the TTS clips drawer
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4106
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying the shared type scale to saved clips and their metadata in the drawer used by WebUI and side panel Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Clip previews and empty guidance use shared body text, and timestamps, segment counts, and metadata tags use shared captions.
- [x] #2 Long provider, backend, and voice labels remain readable at narrow widths with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. This change reuses shared type roles in the existing drawer. No new ADR is needed.
Verification on remote dev fe964be96f. The typography assertions each failed against the original drawer, and Chromium reproduced horizontal overflow in the old tags. All six focused Vitest tests, 48 Chromium layout cases at 240, 320, and 768 px in both client styles, WebUI typecheck, extension compile, and scoped ESLint passed. Bandit found zero Python lines in the touched scope. Shared UI typechecking and the product-state guard match the 12 diagnostics and 27 findings on dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared body text to clip previews and empty guidance and shared captions to clip metadata. Provider, backend, and voice tags wrap within narrow drawers.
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
