---
id: TASK-15952
title: Use shared typography in the side panel Chat composer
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
Continue N25 in GitHub #3132 by adopting shared caption and section-label typography in side panel Chat tool controls, context chips, and connection feedback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Tool metadata and help, context chips, and connection feedback use the caption token. The uppercase Advanced disclosure uses the label token.
- [x] #2 Representative side panel text and actions fit at narrow and wider widths with enlarged theme type.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This migrates existing shared typography roles in the extension composer.
Verified on remote dev at 5dddf221ab. Three regression cases failed on missing shared caption classes before implementation. All 98 focused tests across eight side panel suites passed after migration. Chromium checked rendered tool content, context chips, and connection feedback at 320 and 640 px under both frontend configurations using default and enlarged caption and label sizes. WebUI typechecking, extension compile, scoped ESLint, the Impeccable scan, and git diff --check passed. Shared UI typechecking and the product-state verifier matched existing dev diagnostics. Bandit scanned zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4059
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated eleven fixed pixel overrides in side panel Chat tool feedback, Advanced help, context chips, and connection feedback to shared caption or section-label sizes. The connection action inherits the caption size from its status row.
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
