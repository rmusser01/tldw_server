---
id: TASK-15961
title: Use shared typography in the Chat document generator
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4096
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying the shared type scale to the document generator drawer used by WebUI and extension Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Drawer section labels, supporting copy, document titles, job details and preview notices use the shared type scale.
- [x] #2 Document and job details remain readable with long text in a narrow drawer, and existing actions remain available.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. The existing shared typography roles are sufficient for this component migration. No new ADR is needed.
Verification on remote dev 890c7a59aa. The two typography assertions failed against the original component. All 15 focused Vitest tests, 48 Chromium layout cases with real Drawer and Modal markup and both client styles, WebUI typecheck, extension compile, and scoped ESLint pass. Bandit ran on the touched component scope and found zero Python lines. Shared UI typecheck matches the 12 baseline diagnostics, and the product-state guard matches the 27 baseline findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared caption, label, and body roles to the Chat document generator. Long document titles and job identifiers wrap, and action groups reflow in narrow drawers.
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
