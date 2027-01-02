---
id: TASK-16854
title: Apply Chat type scale and theme checks to Knowledge panel (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat Knowledge helpers, file details and source sorting use off-scale text. Cover the shared panel with the Chat and Notes theme guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use caption sizes for help, errors and controls, reserving label size for uppercase section labels.
- [x] #2 Detect arbitrary font sizes and missing theme colors across Knowledge in both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing Chat guard to Knowledge using the established analyzer. Repo-wide drift reporting stays advisory. Initial checks found 11 hardcoded sizes and missing color utilities including a Quick Chat failure label. bunx vitest run --maxWorkers=2 components/Knowledge/ chat-notes-color-classes.guard.test.ts QuickChatHelper/ passed 171 tests. Playwright Chrome component checks passed at 320/375/768/1024/1920 for captions, uppercase labels, sort target height, keyboard sorting, long-label wrapping and Quick Chat error color. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests and diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Knowledge uses shared caption and label sizes. The panel and Quick Chat use defined theme colors, and the required guard covers Knowledge.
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
