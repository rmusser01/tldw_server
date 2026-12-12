---
id: TASK-15950
title: Use shared typography in Notes dialogs
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- Docs/Design/tldw_web_design_system_contract.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by adopting shared caption and section-label typography in Notes tag management, tag selection, import preview, and shortcut help.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Tag and import metadata use the caption token, and uppercase shortcuts section labels use the label token.
- [x] #2 Representative Notes dialog text follows theme sizing at narrow and wider widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The Notes dialogs adopt existing role-based typography tokens.
Verified on dev at 5dddf221ab. Five regression cases failed on missing text tokens before implementation. All 24 focused tests passed afterward. Chromium exercised actual rendered shortcut, tag picker, tag manager, and import-preview fixtures at 360 and 1280 px in both clients, including default and enlarged caption and label sizes. WebUI typechecking, the Impeccable scan, and git diff --check passed. Scoped ESLint, shared UI typechecking, and the product-state verifier matched existing dev diagnostics. Bandit scanned zero Python lines in the TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4051
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced eight fixed font sizes in Notes dialogs. Tag and import metadata, including parse warnings, use the shared caption size. Shortcut section headings use the shared label size.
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
