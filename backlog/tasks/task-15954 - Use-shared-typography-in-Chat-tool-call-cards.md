---
id: TASK-15954
title: Use shared typography in Chat tool-call cards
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
Continue N25 in GitHub #3132 by using the shared type scale in the expandable tool-call cards shown in WebUI and extension Chat transcripts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Tool summaries and status, arguments, and generic results use the shared caption role. Arguments and Result headings use the uppercase label role.
- [x] #2 Expanded arguments and generic results stay readable and scroll within narrow cards. Tool disclosure and recipe-result rendering still work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This applies the existing typography roles to a shared Chat transcript component, with no new design-system policy.
Based on remote dev at 059ac320c0. The regression test first failed on the missing caption role. All 270 focused tests in 12 suites passed. Chromium verified expanded and collapsed success and error cards under both client styles at 288 and 608 px content widths with default and enlarged type. Long arguments and results scrolled inside each card. WebUI typechecking, extension compilation, and diff checks passed. Scoped ESLint, the shared UI typecheck, and the product-state guard matched dev diagnostics. Bandit found zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4073
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared caption role to the tool summaries, status, arguments, and generic results. Applied the shared label role to Arguments and Result and verified keyboard disclosure and recipe rendering.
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
