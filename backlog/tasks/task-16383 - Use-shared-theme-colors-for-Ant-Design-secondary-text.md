---
id: TASK-16383
title: Use shared theme colors for Ant Design secondary text
status: Done
labels:
- frontend
- design-system
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4208
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close the #3132 N25 gap where Ant Design derives secondary text separately even though both application shells share the palette resolver.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Ant Design secondary, description and tertiary text use the app’s readable secondary color across built-in presets and both modes.
- [x] #2 The shared provider retains the selected primary color, typography, and custom-theme readability fallbacks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This fills a missing alias in the existing shared Ant Design theme builder. Plan: verify which token Ant Design resolves, bind it to the existing readable secondary value, and run the theme tests.
The regression test first reproduced Ant Design’s derived secondary color in 12 built-in palette cases and a custom muted-color fallback case. All 230 shared theme and app-shell tests and 16 WebUI provider tests passed with the fix. Scoped ESLint reported zero warnings or errors and Bandit found no Python files in the touched scope.
Rebased #4208 onto 4fc7b4b34d. Renumbered from TASK-16004 because dev uses that ID for another task. New ID TASK-16383. Verified that the secondary text role is passed through to Ant Design. 143 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both ConfigProviders now use the app’s readable secondary foreground for Ant Design’s secondary text alias, descriptions and tertiary text. The custom palette case exercises its readability fallback and configured font size.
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
