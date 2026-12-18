---
id: TASK-16369
title: 'GitHub #3132: Restore shared colors on Chat controls'
status: Done
labels:
- frontend
- design-system
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace missing Tailwind color utilities in the shared character and persona picker and in the Chat unread notifications badge.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Inactive picker options use the shared base background and remain distinguishable on hover and selection.
- [x] #2 The unread count has a visible theme-aware fill and readable text, with its existing accessible name preserved.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
N25 and CC-12. The WebUI and extension omit bg-background and bg-destructive from generated CSS. Use the base background for inactive picker options and the existing primary foreground pair for the informational count. The side panel character selector was handled separately in #4227. No ADR is needed because this applies existing theme roles.
Issue: https://github.com/rmusser01/tldw_server/issues/3132. Verified 97 focused UI tests and zero Impeccable detector findings. Chromium verified inactive, selected, and hovered option colors in the compiled WebUI and extension CSS. The default unread count contrast was 4.62:1 in light mode and 6.71:1 in dark mode for both. Scoped ESLint matched four existing warnings. Shared UI typecheck matched the 12 existing diagnostics. Bandit found no Python in the touched directories. The existing issue and design document record the theme guidance.
Draft PR: https://github.com/rmusser01/tldw_server/pull/4233.
Renumbered from TASK-16014 during review of #4233 to avoid a task collision on dev under ADR-084.
Rebased #4233 onto a826b72b39. Kept the unread count informational using the paired primary colors and restored the inactive picker background. All 370 theme, notification and picker tests passed with installed PostCSS and Tailwind mapped in a temporary config. ESLint reported four warnings. No Python files changed. TASK-16014 became TASK-16369 and remains In Progress.
Confirmed PR #4233 merged into dev at 41f1a07175d. Rechecked the inactive picker and unread badge tokens. From apps/packages/ui, ./node_modules/.bin/vitest run AssistantSelect.behavior ChatHeader.notifications passed 96 tests as part of the 485-test #3132 rerun. ADR required: no. Uses the existing shared theme.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Chat character and persona picker now paints inactive options with the shared background. The unread badge uses the theme primary fill and its paired foreground for readable contrast.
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
